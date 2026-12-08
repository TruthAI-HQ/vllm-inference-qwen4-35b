"""12-07 row-invariant BF16 decode GEMMs (QWEN4_ROWINV_PAD=<M>, 0 = off).

Hybrid drafting verifies 8 / 16 / 28 rows per step; cuBLAS picks a different kernel for the router GEMM already at
M=16 and for every dense GEMM at M=28, so a row's result depends on the step width (tools/row_invariance_test.py).
One BF16 rounding flip is then amplified ~100x through the layers (hdump: 1e-3 -> 0.1 relative at the last layer)
and can flip even a 14-nat greedy token (eq gen#7 pos 199). Padding every call with 1 < M < PAD rows to exactly
PAD rows makes all decode steps run the same kernel at the same M: row i's bits no longer depend on the width
(tools/row_invariance_pad.py: 0/160 rows differ for widths 8/16/28). Opaque custom op so torch.compile does not trace
the size branch. Cost at PAD=32 measured +0.58 ms/step (mostly the 257x2048 router GEMM).
"""
import os

import torch
import torch.nn.functional as F

from vllm.utils.torch_utils import direct_register_custom_op

PAD = int(os.environ.get("QWEN4_ROWINV_PAD", "0"))
from router_gemm import router_gemm as _router_gemm  # noqa: E402


def _rowinv_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    m = x.shape[0]
    if b is None and 1 <= m <= 32 and w.shape[0] <= 512 and w.shape[1] % 2048 == 0 and w.is_contiguous():
        return _router_gemm(x, w)   # small-N (router + shared_expert_gate): row-invariant Triton kernel, no padding
    if 1 < m < PAD:
        return F.linear(F.pad(x, (0, 0, 0, PAD - m)), w, b)[:m].contiguous()
    return F.linear(x, w, b)


def _rowinv_linear_fake(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    return x.new_empty((x.shape[0], w.shape[0]))


direct_register_custom_op(op_name="qwen4_rowinv_linear", op_func=_rowinv_linear, fake_impl=_rowinv_linear_fake)


def linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    y = torch.ops.vllm.qwen4_rowinv_linear(x2, w, b)
    return y.view(*x.shape[:-1], w.shape[0])
