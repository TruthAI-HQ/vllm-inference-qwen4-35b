# Usage

## Requirements

- RTX PRO Blackwell card (sm_120) with ≥ 72 GB per instance; the production pair is an RTX PRO 6000 (main) and an RTX PRO 5000 72 GB (uncensored)
- Host RAM: 19 GiB for the shared PLE table (`/dev/shm`) + `KVOFF_GIB` (24 GiB) pinned CPU prefix tier per instance
- CUDA toolkit 13.x (`nvcc`) for the JIT-built kernels; set `CUDA_HOME`
- Python 3.12, Linux x86_64

## Install

```bash
./install.sh                    # VENV=.venv  PYTHON=python3.12
```

The script installs vLLM 0.30.0 and FlashInfer 0.6.18.post1, overlays `vllm/`, and installs b12x 1.5.1 into `third_party/b12x`.

## Weights

| model | source |
|---|---|
| target | `RadixArk/Qwen4-35B-A3B-NVFP4` (revision `7d83fac3`) |
| uncensored target | `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` (revision `d5c7e9e0`) |
| drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (revision `cb9d9b21`) |

Make the served copies (config renamed to `qwen4_exp`, compat tokenizer, processor configs) and link the drafter:

```bash
mkdir -p models
.venv/bin/python tools/make_served.py /path/Qwen4-35B-A3B-NVFP4 models/Qwen4-35B-A3B-NVFP4-q4exp
.venv/bin/python tools/make_served.py /path/Qwen4-35B-A3B-UNCENSORED-NVFP4 models/Qwen4-35B-A3B-UNCENSORED-NVFP4-q4exp
ln -s /path/Qwen4-35B-A3B-Dflash2 models/Qwen4-35B-A3B-Dflash2
```

Other locations: set `MODEL` / `DRAFTER_MODEL` in the instance's `cold` section.

Build the shared PLE n-gram table file (both checkpoints carry the same table; both instances map this one file read-only):

```bash
python3 tools/ple_file.py models/Qwen4-35B-A3B-NVFP4-q4exp /dev/shm/qwen4_ple.bin
```

## Run

Per instance, one front proxy and one controller (`main` → public port 8001, engine on 127.0.0.1:18001; `unc` → 8002 / 18002):

```bash
export CUDA_HOME=/usr/local/cuda Q4_GPU_MAIN=0 Q4_GPU_UNC=1     # GPU index or UUID
.venv/bin/python -I tools/hpx.py 8001 18001 live/main.ctl.json &
.venv/bin/python -I tools/hotplug.py main &
.venv/bin/python -I tools/hpx.py 8002 18002 live/unc.ctl.json &
.venv/bin/python -I tools/hotplug.py unc &
```

The controller starts the engine from `live/<inst>.json` (first load takes several minutes, kernels are JIT-built once). Engine output goes to `logs/serve_<inst>_live.log`, controller events to `live/<inst>.log`. Run the four processes under a supervisor with restart on failure. `Q4_GUARD="<command> <args>"` prefixes the engine launch, e.g. with a cgroup wrapper.

To take an instance down, stop its controller, then the engine: `tools/stop.sh 18001`. While the controller runs, an engine that is down for more than 45 s outside a planned restart is relaunched with the running config.

Single engine without proxy or controller:

```bash
PORT=8001 BIND=0.0.0.0 Q35_GPU=0 MAXLEN=262144 scripts/serve.sh
```

## Configuration

`live/<inst>.json` (edit by writing a temporary file and renaming it over):

```json
{"hot":  {"MAXSEQS": 96, "TADD_MS": 136, "DEC_FLOOR_TPS": 37, ...},
 "cold": {"MAXLEN": "1048576", "KVOFF_GIB": "24", "KV_DTYPE": "fp8", ...},
 "drain_max_s": 1800}
```

- `hot`: scheduler values, applied by the running engine within ~1 s.
- `cold`: environment of `scripts/serve.sh`. A change holds new requests at the proxy, waits for in-flight requests to finish (up to `drain_max_s`), restarts the engine and releases the held requests. If the new engine does not become healthy, the previous `cold` set is relaunched.
- Result of each apply: `live/<inst>.status.json`.

`live/<inst>.limit.json`: `{"max_inflight": N}` — generation requests beyond N in flight get HTTP 429 at once.

`GET http://127.0.0.1:8001/hpx/status` (localhost only): in-flight, held, backend state, counters.

### Scheduler (`hot`)

| key | meaning |
|---|---|
| `MAXSEQS` | running requests admitted (≤ engine `max_num_seqs`) |
| `TADD_MS` | prefill time budget added to a decode step |
| `DEC_FLOOR_TPS`, `DEC_TAU` | hold prefill while running streams would drop below this decode rate (`DEC_TAU` = expected tokens per step) |
| `KV_GUARD`, `KV_DEC_HEADROOM` | admit a waiting request only if the KV still needed by the running ones (remaining prompt + `KV_DEC_HEADROOM` tokens each) fits beside it; keeps two 1M-token prompts from being admitted together and preempted |
| `ASYNC_SKIP` | a request whose prefix is still loading from the CPU tier and does not fit yet is skipped instead of blocking the queue |
| `LONG_TOK`, `LONG_SHARE`, `LONG_WINDOW_S` | prompts ≥ `LONG_TOK` get `LONG_SHARE` of wall time over `LONG_WINDOW_S` s |
| `OFFLOAD_STORE_MIN`, `OFFLOAD_STORE_MAX` | prompt-length range written to the CPU tier (0 = no limit) |

### Engine (`cold`, and `scripts/prod.env` defaults)

| variable | meaning |
|---|---|
| `MAXLEN` | max model length |
| `MAXSEQS`, `MNBT` | `max_num_seqs`, `max_num_batched_tokens` |
| `GMU` | GPU memory utilization |
| `KV_DTYPE`, `KV_SKIP` | `fp8` + `sliding_window`: QSA KV in FP8, drafter layers BF16 |
| `KVOFF_GIB` | CPU second-tier prefix cache size (GiB) |
| `PLE_OFFLOAD`, `QWEN4_PLE_FILE`, `QWEN4_PLE_EXACT_PIN` | PLE table in host memory, mapped from the shared file, pinned at exact size |
| `QWEN4_OFFLOAD_PACKED_ALL` | CPU tier keeps the packed whole-block layout when the only groups left out are ring buffers |
| `SERVED_NAME` | served model names, space separated |
| `QWEN4_FAST_FILLDEF`, `QWEN4_B12X_VIEW_CACHE` | less CPU per eager prefill step (steps above the 512-token CUDA-graph size): one schema read per custom-op call, reused b12x workspace views; output unchanged |
| `UNC` | `1` = uncensored checkpoint defaults |
| `MODEL`, `DRAFTER_MODEL` | checkpoint paths |
| `DRAFTER`, `SPEC`, `SPEC_SCHED`, `HYBRID`, `QWEN4_HYB_TIERS` | DFlash2 drafter, max draft tokens, draft tokens per batch-size range, n-gram extension and its verify widths |
| `SPEC0`, `SPEC0_ALIGN`, `SPEC0_MIXED` | single-slot GDN/PLE state for drafts, with prefix caching |
| `MOE`, `QWEN4_MOE_W4A8_DECODE` | b12x MoE, W4A8 decode MoE kernel |
| `HC_FUSED`, `QWEN4_ROWINV_PAD`, `QSA_SORT` | fused hyper-connection mix, batch-invariant kernels, fixed QSA accumulation order |
| `CPUS` | CPU list for `taskset` |

## API

OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) on the proxy port. Model names: `qwen4-35b` (main), `qwen4-35b-uncsr` (uncensored), alias `qwen4-35b-a3b` on both.

Thinking effort: `"chat_template_kwargs": {"reasoning_effort": "xhigh" | "high" | "low"}`; thinking off: `"chat_template_kwargs": {"enable_thinking": false}`. Reasoning text comes back in `message.reasoning` / `delta.reasoning`. Tool calls use the `qwen3_coder` parser. Images and video are accepted as `image_url` / `video_url` content parts.
