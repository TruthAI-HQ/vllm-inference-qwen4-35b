#!/bin/bash
# Qwen4-35B-A3B (ModelOpt NVFP4) on one RTX PRO Blackwell card with vLLM 0.30.0 + the overlay in ../vllm.
# Defaults come from scripts/prod.env (a variable already set in the environment wins). Normally started by
# tools/hotplug.py, which adds the instance's live/<inst>.json "cold" values, PORT, BIND, Q35_GPU and QWEN38_SCHED_HOT.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
while IFS='=' read -r k v; do
  [[ -z $k || $k == \#* ]] && continue
  [[ -z ${!k+x} ]] && export "$k=$v"
done < "$HERE/scripts/prod.env"
VENV=${VENV:-$HERE/.venv}; V=$VENV/bin
PORT="${PORT:-8001}"; SPEC="${SPEC:-0}"; PREFIX="${PREFIX:-1}"; GMU="${GMU:-0.92}"
CPUS="${CPUS:-}"
# served copies made by tools/make_served.py; UNC=1 -> the uncensored checkpoint
if [[ ${UNC:-0} == 1 ]]; then MODEL="${MODEL:-$HERE/models/Qwen4-35B-A3B-UNCENSORED-NVFP4-q4exp}"
else MODEL="${MODEL:-$HERE/models/Qwen4-35B-A3B-NVFP4-q4exp}"; fi
DRAFTER_MODEL="${DRAFTER_MODEL:-$HERE/models/Qwen4-35B-A3B-Dflash2}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${Q35_GPU:-0}

# JIT toolchain (FlashInfer, gdn_defer, moe_w4a8): CUDA 13.x nvcc + the cuBLAS/cuRAND/NVRTC headers and libs of the
# venv's nvidia/cu13 wheels (linked into third_party/cuda-extra by install.sh)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CX=$HERE/third_party/cuda-extra
export FLASHINFER_EXTRA_LDFLAGS="-L$CUDA_HOME/lib -L$CUDA_HOME/lib64 -L$CUDA_HOME/targets/x86_64-linux/lib -L$CX/lib"
export FLASHINFER_EXTRA_CUDAFLAGS="-I$CX/include"
export FLASHINFER_EXTRA_CFLAGS="-I$CX/include -I$CUDA_HOME/targets/x86_64-linux/include"
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export MAX_JOBS=${MAX_JOBS:-8}
export PATH="$V:$CUDA_HOME/bin:$PATH"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900
export VLLM_ENGINE_ITERATION_TIMEOUT_S=600
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HERE/.cache/vllm}
# compile cache off unless COMPILE_CACHE=1 (a stale cached graph survives code changes)
[[ ${COMPILE_CACHE:-0} != 1 ]] && export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_PLE_CPU_OFFLOAD=${PLE_OFFLOAD:-0}
export QWEN27B_KERNELS=$HERE/kernels
export PYTHONPATH=$HERE/kernels${PYTHONPATH:+:$PYTHONPATH}

# W4A8 decode MoE (kernels/moe_w4a8): NVFP4 expert weights, MXFP8 activations, used for small decode batches;
#   dims of the 35B baked in at JIT time
if [[ ${QWEN4_MOE_W4A8_DECODE:-0} == 1 ]]; then
  export MOE_W4A8_DIR=$HERE/kernels/moe_w4a8
  export MOE_W4A8_NVCC="${MOE_W4A8_NVCC:--DMOE_HIDDEN=2048 -DMOE_INTER=512 -DMOE_TOPK=8 -DMOE_EXPERTS=256}"
fi
# SPEC0=1: no per-draft-token GDN/PLE state slots; gdn_defer verifies from the request's single state slot and writes
#   the accepted state back in place. SPEC0_ALIGN=1 keeps prefix caching (block-boundary states go straight into the
#   aligned block). SPEC0_MIXED=1: draft rows of mixed prefill/decode steps also use the deferred kernel.
if [[ ${SPEC0:-0} == 1 ]]; then
  export QWEN4_SPEC0=1 QWEN4_SPEC0_K=${SPEC:-7} QWEN38_GDN_DEFER=1
  if [[ ${SPEC0_ALIGN:-0} == 1 ]]; then export QWEN4_SPEC0_ALIGN=1; else PREFIX=0; fi
fi
[[ ${SPEC0_MIXED:-0} == 1 ]] && export QWEN4_SPEC0_MIXED=1
# HYBRID=1: DFlash2 drafts 7 tokens, a GPU n-gram matcher extends them up to SPEC; the verify width steps through
#   QWEN4_HYB_TIERS (last = SPEC) during long n-gram runs
if [[ ${HYBRID:-0} == 1 ]]; then
  export QWEN4_HYBRID=1 QWEN4_GDN_MTP_MAX=$((SPEC + 1)) GDN_DEFER_NVCC=-DGDN_MAX_MTP=$((SPEC + 1))
fi
# QSA_SORT=1: fixed accumulation order of the selected QSA blocks (prefill reproducible run to run)
[[ ${QSA_SORT:-1} == 1 ]] && export QWEN4_QSA_SORT_TOPK=1
# fused small-batch hyper-connection mix (kernels/hc_fused.py), tile sizes tuned on the PRO 6000
[[ ${HC_FUSED:-0} == 1 ]] && export QWEN4_HC_FUSED=1 HCF_S=${HCF_S:-16} HCF_BN1=${HCF_BN1:-32} HCF_BK1=${HCF_BK1:-512} HCF_W1=${HCF_W1:-4}
# SCHED=1: latency-aware prefill scheduler (vllm/v1/core/sched/qwen38_sched.py); chunk cost n*(C_LIN + C_ATT*(s+n/2)),
#   knobs hot-reloadable through QWEN38_SCHED_HOT
if [[ ${SCHED:-0} == 1 ]]; then
  export QWEN38_SCHED=1 QWEN38_SCHED_TADD_MS=${QWEN38_SCHED_TADD_MS:-136} QWEN38_SCHED_TSOLO_MS=${QWEN38_SCHED_TSOLO_MS:-0}
  export QWEN38_SCHED_CLIN_US=${QWEN38_SCHED_CLIN_US:-41} QWEN38_SCHED_CATT_NS=${QWEN38_SCHED_CATT_NS:-0.034}
fi
EXTRA=()
[[ ${PLE_OFFLOAD:-0} == 1 ]] && EXTRA+=(--engram-config '{"cpu_offload": true}')
# KVOFF_GIB: CPU second-tier prefix cache in pinned host memory (per instance)
[[ -n ${KVOFF_GIB:-} && ${KVOFF_GIB:-0} != 0 ]] && EXTRA+=(--kv-offloading-size "$KVOFF_GIB")
# KV_DTYPE=fp8 + KV_SKIP=sliding_window: QSA main KV in FP8, drafter (sliding-window) layers stay BF16
[[ -n ${KV_DTYPE:-} ]] && EXTRA+=(--kv-cache-dtype "$KV_DTYPE")
[[ -n ${KV_SKIP:-} ]] && EXTRA+=(--kv-cache-dtype-skip-layers $KV_SKIP)
[[ -n ${KVGIB:-} ]] && EXTRA+=(--kv-cache-memory-bytes "$(python3 -c "print(int($KVGIB*2**30))")")
# DRAFTER=dflash2: block-diffusion drafter; SPEC_SCHED='[[lo,hi,k],...]' = verify width k per running-batch-size range
if [[ ${DRAFTER:-} == dflash2 ]]; then
  [[ -z ${DFLASH2_DRAFT_VOCAB:-} ]] && export DFLASH2_DRAFT_VOCAB=$HERE/assets/draft_vocab_98304.pt
  EXTRA+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFTER_MODEL\",\"num_speculative_tokens\":${SPEC/#0/7},\"disable_eagle_block_drop\":true${DRAFT_SAMPLE:+,\"draft_sample_method\":\"$DRAFT_SAMPLE\"}${SPEC_SCHED:+,\"num_speculative_tokens_per_batch_size\":$SPEC_SCHED}}")
fi
if [[ $PREFIX == 1 ]]; then EXTRA+=(--enable-prefix-caching); else EXTRA+=(--no-enable-prefix-caching); fi
# MOE=b12x: NVFP4 MoE through b12x 1.5.1 (third_party/b12x)
[[ -n ${MOE:-} ]] && EXTRA+=(--moe-backend "$MOE")
[[ ${MOE:-} == b12x ]] && export PYTHONPATH=$HERE/third_party/b12x:$PYTHONPATH
# engine-internal sockets (gloo, NCCL, vLLM) on loopback
export VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1} VLLM_LOOPBACK_IP=${VLLM_LOOPBACK_IP:-127.0.0.1} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
PIN=(); [[ -n $CPUS ]] && PIN=(taskset -c "$CPUS")
exec "${PIN[@]}" "$V/vllm" serve "$MODEL" \
  --served-model-name ${SERVED_NAME:-qwen4-35b} \
  --host "${BIND:-127.0.0.1}" --port "$PORT" \
  --quantization modelopt \
  --max-model-len "${MAXLEN:-262144}" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --trust-remote-code \
  --seed 0 \
  --gpu-memory-utilization "$GMU" \
  --max-num-seqs "${MAXSEQS:-2}" \
  --max-num-batched-tokens "${MNBT:-16384}" \
  --enable-chunked-prefill --no-enable-flashinfer-autotune \
  "${EXTRA[@]}"
