"""Generate and score a fixed article-separated v8 evaluation set.

The set comes from `mlx_data_v8_factonly/valid_with_ids.jsonl`, whose source
articles and normalized input/target text do not occur in v8 training. Scores
are diagnostic heuristics: they catch dropped numbers/names, incomplete output,
copying, and common footer/loop artifacts. They do not replace human review.

Usage:
  ./mlx-env/bin/python3 evaluate_v8.py none base
  ./mlx-env/bin/python3 evaluate_v8.py adapters_v8_full_epoch v8_final
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


SYSTEM_PROMPT = (
    "Rewrite the following AI-generated text to sound naturally human-written. "
    "Preserve its meaning, facts, names, numbers, point of view, and intent. "
    "Do not add new claims or commentary. Return only the rewritten text."
)
VALID = Path("mlx_data_v8_factonly/valid_with_ids.jsonl")
RESULTS = Path("results")
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:[,.]\d+)?%?(?![\w.])")
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.I)
FOOTER_RE = re.compile(
    r"(?:subscribe|thanks for reading|leave a comment|share this|follow me|sign up)",
    re.I,
)


def normalized(text):
    return " ".join(text.lower().split())


def markers(text):
    return sorted(set(NUMBER_RE.findall(text)) | set(NAME_RE.findall(text)))


def shingles(text, n=4):
    words = WORD_RE.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def score(source, output):
    source_marks = markers(source)
    norm_output = normalized(output)
    retained = [m for m in source_marks if normalized(m) in norm_output]
    source_shingles = shingles(source)
    output_shingles = shingles(output)
    union = source_shingles | output_shingles
    copy_jaccard = len(source_shingles & output_shingles) / len(union) if union else 0.0
    words = WORD_RE.findall(output)
    repeated_tail = len(words) >= 16 and words[-8:] == words[-16:-8]
    return {
        "source_markers": source_marks,
        "retained_markers": retained,
        "marker_recall": len(retained) / len(source_marks) if source_marks else None,
        "output_words": len(words),
        "length_ratio": len(output) / max(1, len(source)),
        "copy_4gram_jaccard": copy_jaccard,
        "ends_with_terminal_punctuation": bool(re.search(r'[.!?\"”’)]\s*$', output)),
        "has_footer": bool(FOOTER_RE.search(output[-400:])),
        "repeated_tail": repeated_tail,
    }


def select_rows(limit):
    rows = [json.loads(line) for line in VALID.open() if line.strip()]
    rows.sort(key=lambda r: hashlib.sha256(("v8-eval-2026-10-02:" + r["id"]).encode()).hexdigest())
    return rows[:limit]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", help="adapter directory or 'none' for base model")
    parser.add_argument("tag")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=1400)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be positive")
    rows = select_rows(args.limit)
    if args.adapter == "none":
        model, tokenizer = load("./qwen27b-mlx")
    else:
        model, tokenizer = load("./qwen27b-mlx", adapter_path=args.adapter)
    sampler = make_sampler(temp=args.temperature, top_p=0.9)
    generated = []
    for index, row in enumerate(rows, 1):
        source = row["messages"][1]["content"]
        reference = row["messages"][-1]["content"]
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": source}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        output = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens,
                          sampler=sampler, verbose=False).strip()
        generated.append({
            "id": row["id"], "article_id": row["article_id"], "input": source,
            "human_reference": reference, "generated": output, "scores": score(source, output),
        })
        print(f"{index}/{len(rows)} {row['id']} {len(output)} chars", flush=True)
    recalls = [r["scores"]["marker_recall"] for r in generated if r["scores"]["marker_recall"] is not None]
    summary = {
        "tag": args.tag, "adapter": args.adapter, "limit": len(generated),
        "system_prompt": SYSTEM_PROMPT,
        "mean_marker_recall": sum(recalls) / len(recalls) if recalls else None,
        "complete_outputs": sum(r["scores"]["ends_with_terminal_punctuation"] for r in generated),
        "footers": sum(r["scores"]["has_footer"] for r in generated),
        "repeated_tails": sum(r["scores"]["repeated_tail"] for r in generated),
        "high_copy_outputs": sum(r["scores"]["copy_4gram_jaccard"] > 0.35 for r in generated),
        "mean_length_ratio": sum(r["scores"]["length_ratio"] for r in generated) / len(generated),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.tag}_v8_eval.json").write_text(json.dumps({"summary": summary, "samples": generated}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
