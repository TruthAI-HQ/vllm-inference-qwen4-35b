"""FP8 W8A8 for every BF16 dense projection of the Qwen4-35B target (12-06, owner: "all BF16 -> FP8").

Same numerics as kernels/drafter_fp8.py (per-output-channel FP8 e4m3 weight, dynamic per-token FP8
activation, cutlass_scaled_mm), plus N padding to a multiple of 16 (cutlass constraint) so that the HC down+inject
projection (N 260) and shared_expert_gate (N 1) convert too: padded rows are zero with scale 1 and the output is sliced
back. Converted in process_weights_after_loading (the BF16 weight is released there). Fused HC kernels read layer._w8 / layer._ws / layer._n directly (hc_fused.py W8 path).
"""
import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max

# ---- 12-06 decode path: weight-only FP8 (W8A16) for M <= _W8A16_MAXM ---------------------------------------------
# Profile of cfg final: every W8A8 GEMM is preceded by its own dynamic per-token quant kernel (~200 launches/step,
# ~0.4 ms of a 7.5 ms chat step). The producers (HC up_gatemix, gated norm, act_and_mul) tile over columns, so none can
# compute the per-token row max -> instead the decode GEMM reads the FP8 weight, converts it to bf16 in registers (exact)
# and multiplies bf16 activations: no activation quant at all, and more accurate than W8A8. Split-K partials are reduced
# by the last CTA of each N tile in a fixed order (deterministic, one launch), as in hc_fused. Prefill keeps cutlass W8A8.
import os as _os
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_W8A16 = _os.environ.get("QWEN4_DENSE_FP8_W8A16", "0") == "1"
_W8A16_MAXM = int(_os.environ.get("QWEN4_DENSE_FP8_W8A16_MAXM", "32"))
_W8A16_CTAS = int(_os.environ.get("QWEN4_DENSE_FP8_W8A16_CTAS", "376"))   # split-K until >= this many CTAs
_BN, _BK = 64, 128


@triton.jit
def _w8a16_kernel(x_ptr, w_ptr, s_ptr, part_ptr, cnt_ptr, y_ptr, M, N, stride_x, stride_w, stride_y,
                  S: tl.constexpr, KS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  NPAD: tl.constexpr):
    sk = tl.program_id(0)
    nb = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = nb * BN + tl.arange(0, BN)
    mm = offs_m < M
    mn = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.static_range(0, KS, BK):
        offs_k = sk * KS + kk + tl.arange(0, BK)
        x = tl.load(x_ptr + offs_m[:, None] * stride_x + offs_k[None, :], mask=mm[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_w + offs_k[None, :], mask=mn[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
    yp = y_ptr + offs_m[:, None] * stride_y + offs_n[None, :]
    if S == 1:
        out = acc * tl.load(s_ptr + offs_n, mask=mn, other=0.0)[None, :]
        tl.store(yp, out.to(y_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])
    else:
        pp = part_ptr + (sk * BM + offs_m[:, None]) * NPAD + offs_n[None, :]
        tl.store(pp, acc)
        done = tl.atomic_add(cnt_ptr + nb, 1, sem="acq_rel")
        if done == S - 1:
            tot = tl.zeros((BM, BN), dtype=tl.float32)
            for ss in range(S):  # fixed order -> run-to-run identical
                tot += tl.load(part_ptr + (ss * BM + offs_m[:, None]) * NPAD + offs_n[None, :])
            out = tot * tl.load(s_ptr + offs_n, mask=mn, other=0.0)[None, :]
            tl.store(yp, out.to(y_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])
            tl.atomic_xchg(cnt_ptr + nb, 0)


_WORK = {}


def _w8a16_plan(n, k):
    nt = triton.cdiv(n, _BN)
    s = 1
    while nt * s < _W8A16_CTAS and k % (2 * s * _BK) == 0:
        s *= 2
    return s


def w8a16_mm(x2, w, ws, n):
    """x2 [M <= 32, K] bf16, w [Npad, K] fp8 e4m3 (row-major), ws [Npad] fp32 -> [M, n] bf16."""
    m, k = x2.shape
    bm = max(16, triton.next_power_of_2(m))
    s = _w8a16_plan(n, k)
    npad = triton.cdiv(n, _BN) * _BN
    key = (npad, s, bm, x2.device)
    if key not in _WORK:
        _WORK[key] = (torch.empty(s * bm * npad if s > 1 else 1, dtype=torch.float32, device=x2.device),
                      torch.zeros(npad // _BN, dtype=torch.int32, device=x2.device))
    part, cnt = _WORK[key]
    y = torch.empty((m, n), dtype=x2.dtype, device=x2.device)
    _w8a16_kernel[(s, npad // _BN)](x2, w, ws, part, cnt, y, m, n, x2.stride(0), w.stride(0), y.stride(0),
                                    S=s, KS=k // s, BM=bm, BN=_BN, BK=_BK, NPAD=npad, num_warps=4)
    return y


def _dense_fp8_mm(x2: torch.Tensor, w8t: torch.Tensor, ws: torch.Tensor, n: int) -> torch.Tensor:
    if _W8A16 and 0 < x2.shape[0] <= _W8A16_MAXM:
        return w8a16_mm(x2, w8t.t(), ws.view(-1), n)
    xq, xs = ops.scaled_fp8_quant(x2, use_per_token_if_dynamic=True)
    y = ops.cutlass_scaled_mm(xq, w8t, xs, ws, x2.dtype)
    return y if y.shape[1] == n else y[:, :n].contiguous()


def _dense_fp8_mm_fake(x2: torch.Tensor, w8t: torch.Tensor, ws: torch.Tensor, n: int) -> torch.Tensor:
    return x2.new_empty((x2.shape[0], n))


direct_register_custom_op(op_name="qwen4_dense_fp8_mm", op_func=_dense_fp8_mm, fake_impl=_dense_fp8_mm_fake)


def _convert(layer):
    w = layer.weight.data
    n, k = w.shape
    assert k % 16 == 0, f"dense_fp8: K {k} not a multiple of 16"
    npad = -(-n // 16) * 16
    scale = (w.float().abs().amax(dim=1) / _FP8_MAX).clamp(min=1e-12)
    w8 = torch.zeros((npad, k), dtype=torch.float8_e4m3fn, device=w.device)
    w8[:n] = (w.float() / scale[:, None]).to(torch.float8_e4m3fn)
    ws = torch.ones(npad, dtype=torch.float32, device=w.device)
    ws[:n] = scale
    layer._w8 = w8.t()                      # [K, Npad] column-major view, as cutlass_scaled_mm wants
    layer._ws = ws.view(1, -1).contiguous()
    layer._n = n
    layer.weight.data = torch.empty(0, dtype=w.dtype, device=w.device)


class DenseFp8LinearMethod(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer):
        # eager conversion right after loading (not lazily in apply: the target forward is torch.compile'd, and the
        # freed BF16 memory is then available when the KV cache is sized)
        super().process_weights_after_loading(layer)
        _convert(layer)

    def apply(self, layer, x, bias=None):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        y = torch.ops.vllm.qwen4_dense_fp8_mm(x2, layer._w8, layer._ws, layer._n)
        if bias is not None:
            y = y + bias
        return y.view(*x.shape[:-1], layer._n)


def install(module, suffixes) -> dict:
    """Swap UnquantizedLinearMethod -> DenseFp8LinearMethod on modules whose name ends in one of `suffixes`."""
    counts = {}
    for name, m in module.named_modules():
        sfx = name.rsplit(".", 1)[-1]
        if sfx in suffixes and type(getattr(m, "quant_method", None)) is UnquantizedLinearMethod:
            m.quant_method = DenseFp8LinearMethod()
            counts[sfx] = counts.get(sfx, 0) + 1
    return counts


def fused_weight(layer):
    """(weight [N, K], per-row scale [N] or None) for kernels that read the weight directly (hc_fused)."""
    if hasattr(layer, "_w8"):
        return layer._w8.t()[: layer._n], layer._ws.view(-1)[: layer._n]
    return layer.weight, None
