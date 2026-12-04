"""Stage-2 data audit: the base model (no adapter) judges each (ai, human) training pair.

Usage: python3 judge_data.py <n_pairs|all> [seed]
Samples pairs at random (seed), skips ids already in results/data_audit_judge.jsonl (resumable),
appends one JSON verdict per pair.
"""
import json
import random
import re
import sys
import os
import time

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

SRC = "data/corrected_pairs_qwen_corpus_v4flash.jsonl"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "./qwen27b-mlx")
OUT = "results/data_audit_judge" + ("" if "qwen" in JUDGE_MODEL else "_" + os.path.basename(JUDGE_MODEL.rstrip("/"))) + ".jsonl"
MAX_CHARS = 2500

JUDGE_PROMPT = """You are auditing training data for a model that rewrites AI-generated text into human-sounding text.
Each example is a pair: INPUT (AI-written) and TARGET (real human writing the model will learn to produce from INPUT).

Score the pair on three 1-5 scales:
- human_quality: is TARGET clean, self-contained prose worth imitating? 1 = navigation/boilerplate, code or command dumps, link lists, quoted email fragments, starts or ends mid-sentence; 5 = coherent, well-written paragraphs.
- content_match: could TARGET reasonably be produced as a rewrite of INPUT? 1 = different content, TARGET adds many facts, names or claims not in INPUT; 5 = same points, same facts, only the voice differs.
- input_is_ai_like: does INPUT read like typical AI-generated prose? 1 = no, 5 = clearly.

Then give keep: true if this pair would teach good rewriting, false otherwise, and a reason of at most 12 words.

INPUT:
<<<{ai}>>>

TARGET:
<<<{human}>>>

Reply with only JSON: {{"human_quality": n, "content_match": n, "input_is_ai_like": n, "keep": true/false, "reason": "..."}}"""


def clip(t):
    return t if len(t) <= MAX_CHARS else t[:MAX_CHARS] + " [...]"


def main():
    n_arg = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rows = [json.loads(l) for l in open(SRC)]
    random.Random(seed).shuffle(rows)
    done = set()
    try:
        done = {json.loads(l)["id"] for l in open(OUT)}
    except FileNotFoundError:
        pass
    todo = [r for r in rows if r["id"] not in done]
    if n_arg != "all":
        todo = todo[: int(n_arg)]

    model, tokenizer = load(JUDGE_MODEL)
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    with open(OUT, "a") as f:
        for k, r in enumerate(todo, 1):
            msgs = [{"role": "user", "content": JUDGE_PROMPT.format(ai=clip(r["ai"]), human=clip(r["human"]))}]
            prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
            out = generate(model, tokenizer, prompt=prompt, max_tokens=80, sampler=sampler, verbose=False)
            m = re.search(r"\{.*\}", out, re.S)
            try:
                v = json.loads(m.group(0)) if m else {"parse_error": out}
            except json.JSONDecodeError:
                v = {"parse_error": out}
            v["id"] = r["id"]
            f.write(json.dumps(v) + "\n")
            f.flush()
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"{k}/{len(todo)}  {el / k:.1f}s/pair  eta {(len(todo) - k) * el / k / 3600:.1f}h", flush=True)


if __name__ == "__main__":
    main()
