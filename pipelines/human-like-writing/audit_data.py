"""Stage-1 data audit: cheap, deterministic quality signals for every (ai, human) pair
in data/corrected_pairs_qwen_corpus_v4flash.jsonl. No model calls.

Writes results/data_audit_stage1.jsonl (one row of signals per pair) and prints a summary.

Signals:
  footer          human tail contains newsletter/social boilerplate (Subscribe, Share, ...)
  junk_lines      share of human lines that look like nav/captions/links, not prose
  cut_start/end   human chunk starts lowercase / ends without terminal punctuation (mid-sentence)
  len_ratio       len(human) / len(ai)
  fact_support    share of the human target's "facts" (numbers, capitalized names) that also
                  appear in the AI input -- low = target asks the model to invent content
  content_jacc    Jaccard overlap of content words between ai and human
  full_tokens     templated train length (prompt + target), same template as training
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from mlx_lm.tokenizer_utils import load as load_tokenizer

SRC = "data/corrected_pairs_qwen_corpus_v4flash.jsonl"
OUT = "results/data_audit_stage1.jsonl"
SYSTEM_PROMPT = "Rewrite the following AI-generated text to sound genuinely human-written, not AI-generated."

FOOTER_RE = re.compile(
    r"(subscribe|share this|share$|thanks for reading|leave a comment|comment below|"
    r"newsletter|follow me|sign up|read more|click here|like this post|patreon|buy me a coffee)",
    re.I | re.M,
)
JUNK_LINE_RE = re.compile(
    r"^(\s*(image|photo|source|credit|via|caption|figure|fig\.|advertisement|share|tweet|"
    r"subscribe|posted (by|on|in)|tags?:|filed under|related:)\b|.*https?://|\s*\S{0,3}\s*$)",
    re.I,
)
STOP = set("""a an the and or but if of to in on at for with by from as is are was were be been being
it its this that these those i you he she we they me him her us them my your his our their not no
so than then there here what which who whom when where why how all any some can could would should
will just do does did have has had about into over after before up down out more most very also""".split())
FACT_RE = re.compile(r"\b(\d[\d,.%]*|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")


def facts(text):
    found = set()
    for m in FACT_RE.finditer(text):
        tok = m.group(1)
        start = m.start()
        # skip capitalized words that only start a sentence
        prev = text[max(0, start - 2):start]
        if tok[0].isupper() and (start == 0 or re.search(r"[.!?\n]\s?$", prev)) and " " not in tok:
            continue
        if tok.lower() in STOP:
            continue
        found.add(tok.lower())
    return found


def content_words(text):
    return {w for w in re.findall(r"[a-z']{4,}", text.lower()) if w not in STOP}


def main():
    tok = load_tokenizer(Path("./qwen27b-mlx"))
    rows = [json.loads(l) for l in open(SRC)]
    human_heads = Counter(r["human"][:200] for r in rows)
    out = []
    for r in rows:
        h, a = r["human"], r["ai"]
        lines = [l for l in h.split("\n") if l.strip()]
        hf, af = facts(h), facts(a)
        aw, hw = content_words(a), content_words(h)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": a},
                {"role": "assistant", "content": h}]
        full = len(tok.apply_chat_template(msgs, enable_thinking=False))
        tail = h.strip()[-300:]
        out.append({
            "id": r["id"],
            "human_chars": len(h), "ai_chars": len(a),
            "len_ratio": round(len(h) / max(1, len(a)), 3),
            "full_tokens": full,
            "footer": bool(FOOTER_RE.search(tail)),
            "junk_lines": round(sum(bool(JUNK_LINE_RE.match(l)) for l in lines) / max(1, len(lines)), 3),
            "cut_start": bool(re.match(r"^[a-z,;)]", h.strip())),
            "cut_end": not bool(re.search(r"[.!?\"'”’)\]]\s*$", h.strip())),
            "n_facts": len(hf),
            "fact_support": round(len(hf & af) / len(hf), 3) if hf else None,
            "content_jacc": round(len(aw & hw) / max(1, len(aw | hw)), 3),
            "dup_head": human_heads[h[:200]] > 1,
        })
    Path("results").mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")

    n = len(out)
    pct = lambda k: f"{100 * sum(bool(o[k]) for o in out) / n:.1f}%"
    def q(key, vals=None):
        v = sorted(x for x in (vals or [o[key] for o in out]) if x is not None)
        return " / ".join(f"{v[int(p * (len(v) - 1))]}" for p in (0.1, 0.25, 0.5, 0.75, 0.9))
    print(f"pairs: {n}")
    print(f"fits in 1024 tokens: {100 * sum(o['full_tokens'] <= 1024 for o in out) / n:.1f}%   "
          f"fits in 4096: {100 * sum(o['full_tokens'] <= 4096 for o in out) / n:.1f}%")
    print(f"full_tokens p10/25/50/75/90: {q('full_tokens')}")
    print(f"footer in human tail: {pct('footer')}")
    print(f"cut mid-sentence start: {pct('cut_start')}   end: {pct('cut_end')}")
    print(f"duplicate human heads: {pct('dup_head')}")
    print(f"junk_lines p10/25/50/75/90: {q('junk_lines')}   pairs with >20% junk lines: "
          f"{100 * sum(o['junk_lines'] > 0.2 for o in out) / n:.1f}%")
    print(f"len_ratio human/ai p10/25/50/75/90: {q('len_ratio')}")
    print(f"fact_support p10/25/50/75/90: {q('fact_support')}   (pairs with facts: "
          f"{sum(o['fact_support'] is not None for o in out)})")
    print(f"content_jacc p10/25/50/75/90: {q('content_jacc')}")


if __name__ == "__main__":
    sys.exit(main())
