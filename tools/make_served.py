"""Builds a vLLM-0.30-servable copy of a Qwen4-35B-A3B ModelOpt NVFP4 checkpoint.

The 35B uses the qwen4_exp architecture at smaller dims (hidden 2048, 40 layers, 256 experts, top-8), but vLLM 0.30
registers it only as qwen4_exp -> model_type / architectures are renamed in config.json. Tokenizer: the checkpoint's
tokenizer-compat/ (HF tokenizers backend + chat template with reasoning_effort) goes to the top level, with the
reasoning / tool / FIM tokens marked non-special so the qwen3 reasoning and tool parsers see them in the text.
Processor configs: assets/processor (Qwen3VLProcessor, patch 16, merge 2, mean/std 0.5).
Weights are copied (put DST on NVMe); everything else is rewritten.

usage: make_served.py SRC DST
"""
import json
import os
import shutil
import sys

src, dst = sys.argv[1:3]
ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "processor")
NON_SPECIAL = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
               "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"}
os.makedirs(dst, exist_ok=True)
for f in sorted(os.listdir(src)):
    if f.endswith(".safetensors") or f in ("model.safetensors.index.json", "hf_quant_config.json", "generation_config.json"):
        s, d = os.path.join(src, f), os.path.join(dst, f)
        if not (os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s)):
            shutil.copyfile(s, d + ".part"); os.replace(d + ".part", d)
for f in os.listdir(os.path.join(src, "tokenizer-compat")):
    shutil.copyfile(os.path.join(src, "tokenizer-compat", f), os.path.join(dst, f))
tj = json.load(open(os.path.join(dst, "tokenizer.json")))
for t in tj["added_tokens"]:
    if t["content"] in NON_SPECIAL:
        t["special"] = False
json.dump(tj, open(os.path.join(dst, "tokenizer.json"), "w"), ensure_ascii=False)
tc = json.load(open(os.path.join(dst, "tokenizer_config.json")))
for v in tc.get("added_tokens_decoder", {}).values():
    if v["content"] in NON_SPECIAL:
        v["special"] = False
json.dump(tc, open(os.path.join(dst, "tokenizer_config.json"), "w"), ensure_ascii=False, indent=2)
for f in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
    shutil.copyfile(os.path.join(ASSETS, f), os.path.join(dst, f))
c = json.load(open(os.path.join(src, "config.json")))
c["architectures"] = ["Qwen4ExpForConditionalGeneration"]
c["model_type"] = "qwen4_exp"
c["text_config"]["model_type"] = "qwen4_exp_text"
if "vision_config" in c:
    c["vision_config"]["model_type"] = "qwen4_exp_vision"
json.dump(c, open(os.path.join(dst, "config.json"), "w"), indent=2)
print("done", dst)
