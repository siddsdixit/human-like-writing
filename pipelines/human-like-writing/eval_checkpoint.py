"""Score one adapter checkpoint on the same 5 held-out inputs used for v4's base-vs-adapted
stylometry (results/v4_held_out_samples.json), so every checkpoint is compared like-for-like.

Usage: python3 eval_checkpoint.py <adapter_dir> <tag>
Writes results/<tag>_samples.json and results/<tag>_for_eval.jsonl, then prints stylometry.
Run run_v4_echo_test.py <adapter_dir> results/ood_echo_test_<tag>.json separately for the echo check.
"""
import json
import sys

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from human_like_writing import evaluate

MODEL_PATH = "./qwen27b-mlx"
SYSTEM_PROMPT = "Rewrite the following AI-generated text to sound genuinely human-written, not AI-generated."

adapter_dir, tag = sys.argv[1], sys.argv[2]

with open("results/v4_held_out_samples.json") as f:
    inputs = json.load(f)

mx.random.seed(0)
if adapter_dir == "none":
    # base model, no adapter
    model, tokenizer = load(MODEL_PATH)
elif adapter_dir.startswith("full:"):
    # a standalone fused MLX model (e.g. a cloud-trained adapter merged into
    # the base weights and converted with mlx_lm.convert -- see
    # cloud/convert_to_mlx.py), not a LoRA adapter on top of MODEL_PATH
    model, tokenizer = load(adapter_dir[len("full:"):])
else:
    model, tokenizer = load(MODEL_PATH, adapter_path=adapter_dir)

samples = []
for s in inputs:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": s["ai_input"]}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    out = generate(model, tokenizer, prompt=prompt, max_tokens=500, sampler=make_sampler(temp=0.7, top_p=0.9), verbose=False).strip()
    samples.append({"id": s["id"], "ai_input": s["ai_input"], "human_reference": s["human_reference"], "generated": out})
    print(f"{s['id']}: {len(out)} chars", flush=True)

with open(f"results/{tag}_samples.json", "w") as f:
    json.dump(samples, f, indent=2)
with open(f"results/{tag}_for_eval.jsonl", "w") as f:
    for s in samples:
        f.write(json.dumps({"id": s["id"], "text": s["generated"]}) + "\n")

evaluate.main([
    "--human", "data/raw.jsonl", "--human-field", "text",
    "--generated", f"results/{tag}_for_eval.jsonl", "--generated-field", "text",
    "--truncate-words", "100",
])
