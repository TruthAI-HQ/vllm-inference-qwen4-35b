# vllm-inference-qwen4-35b

Qwen4-35B-A3B (ModelOpt NVFP4) served with vLLM 0.30.0 on RTX PRO Blackwell cards, up to 1M tokens of context per request. The stack runs the qwen4_exp model code with hybrid speculative decoding (block-diffusion drafter + GPU n-gram extender, up to 27 draft tokens), single-slot GDN state for draft tokens, FP8 KV for sparse QSA attention, hand-written sm_120a kernels, a latency-aware prefill scheduler with a long-prompt lane, a CPU second-tier prefix cache, and a front proxy that applies configuration changes without dropping requests.

Two instances run side by side: the stock checkpoint on an RTX PRO 6000 (96 GB) and an uncensored checkpoint on an RTX PRO 5000 (72 GB).

Usage: [docs/USAGE.md](docs/USAGE.md)

## Performance

Measured on an RTX PRO 6000 Blackwell Workstation Edition (main) and an RTX PRO 5000 72 GB Blackwell (uncensored), production configuration (`scripts/prod.env` + `live/<inst>.json`).

**Single stream, tok/s** (RTX PRO 6000)

| | chat | math | code | copy-edit |
|---|---|---|---|---|
| stock vLLM 0.30, no speculation | 159 | 159 | 159 | – |
| this stack | 228 | 504 | 355 | 992 |

The uncensored checkpoint on the RTX PRO 5000 runs 179 / 419 / 286 tok/s (chat / math / code).

**Concurrency** (closed loop, ~2K-token prompts, 512 output tokens)

| concurrent requests | 1 | 16 | 32 | 64 | 96 |
|---|---|---|---|---|---|
| aggregate output tok/s | 233 | 1,388 | 1,807 | 2,306 | 2,360 |
| per-stream tok/s | 247 | 90 | 60 | 51 | 50 |

RTX PRO 6000 with a per-stream decode floor of ~50 tok/s. With the production scheduler values (throughput first) the 6000 delivers 2,321 tok/s at 96 concurrent requests, first token after 0.72 s (p50) / 4.37 s (p90); the RTX PRO 5000, capped at 64 running requests, delivers 1,790 tok/s.

**Context**

| | RTX PRO 6000 | RTX PRO 5000 |
|---|---|---|
| KV pool (FP8 QSA KV) | 5,081,183 tokens | 3,013,431 tokens |
| full 1M-token requests that fit at once | 4.85 | 2.87 |

| context | 1.5K | 25K | 101K | 323K |
|---|---|---|---|---|
| decode step, 1 stream | 9.1 ms | 9.2 ms | 9.2 ms | 9.1 ms |

Decode time stays flat with context (8.9–9.2 ms up to 512K) because QSA sparse attention reads a fixed 2,048-token budget. Cold prefill: 46.7K tokens in 1.83 s, 416K tokens in 18.5 s. With 96 chat streams running, a 967K-token prompt gets its first token after 448 s while the chats keep decoding.

**Soak** (6 h, mixed chat / agent sessions up to 64K / one 0.2–1M-token prompt at a time, 96 + 64 concurrent)

87,781 requests, 0 errors, 0 preemptions, 0 proxy errors through 11 configuration restarts. 154 long prompts of 181K–1.045M tokens completed; the CPU prefix tier served 77.9M prompt tokens.

**Output quality**

| check | result |
|---|---|
| hybrid speculation (up to 27 drafts) vs fixed 7 drafts, greedy, 8 prompts | 8,192 / 8,192 tokens identical |
| uncensored checkpoint, same check | 8,159 / 8,159 identical |
| FP8 KV vs BF16 KV, teacher-forced, 63,087 tokens | top-1 agreement 94.2–94.4 % (BF16 vs BF16: 94.3 %), ΔNLL within noise |

## What is inside

- **Speculative decoding.** A DFlash2 block-diffusion drafter proposes 7 tokens; a GPU n-gram matcher extends them up to 27 when the text repeats, and the verify width steps 7 → 15 → 27. Drafts are sampled probabilistically, so the output distribution is unchanged. The draft count shrinks as the batch grows (27 / 7 / 5 / 3 / 2).
- **SPEC0.** GDN and PLE state keep one slot per request instead of one per draft token; `gdn_defer` verifies against that slot and writes the accepted state back in place. Prefix caching keeps working.
- **Batch-invariant kernels.** Dense GEMMs, the router, the hyper-connection mix, the QSA split and GDN `in_proj_ba` give the same result for a row whatever the batch width, so a wider verify step never changes the output.
- **FP8 KV.** The QSA main KV is stored in FP8 E4M3; the sparse attention kernel reads FP8 directly (1.7–1.8× the BF16 kernel). Drafter layers keep BF16 KV.
- **Kernels (sm_120a).**
  - `moe_w4a8`: decode MoE for 1–64 tokens, NVFP4 weights × MXFP8 activations, dims set at JIT time.
  - `gdn_defer`: GDN verify and materialize kernels for steps of up to 28 tokens.
  - `hc_fused`: hyper-connection mix in two kernels instead of five, tuned for the 35B shapes.
  - Drafter: fused dynamic convolution and FP8 projections, plus a 98,304-token draft vocabulary.
- **MoE.** Prefill uses b12x W4A4, decode uses `moe_w4a8`.
- **Scheduler.** Prefill chunks are sized from a cost model fitted on the card. A long-prompt lane gives prompts of ≥ 100K tokens a fixed share of wall time, so they finish while chats keep their speed. A KV guard admits requests only when their output fits in the pool.
- **Memory.** The PLE n-gram table (19 GiB FP8) is one read-only file in shared memory that both instances map. A CPU tier of 24 GiB per instance holds evicted prefix blocks for prompts of 10K tokens and more.
- **Hot configuration.** `tools/hpx.py` sits in front of each engine. Scheduler values in `live/<inst>.json` apply within a second; engine-level changes drain the engine, restart it and replay held requests, with automatic rollback if the new configuration does not come up.

## License

Apache-2.0. The files under `vllm/` are modified copies of vLLM 0.30.0 files (Apache-2.0); see [NOTICE](NOTICE).
