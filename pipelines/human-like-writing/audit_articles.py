"""Article-level audit of data/raw_full.jsonl (the human corpus), before any chunking/pairing.

Stage 1 (default): cheap signals for every article -> results/article_audit_stage1.jsonl
Stage 2 (`judge <n|all> [seed]`): base model judges each article -> results/article_audit_judge.jsonl
  (resumable; skips ids already judged)
"""
import json
import random
import re
import sys
import os
import time
from collections import Counter

SRC = "data/raw_full.jsonl"
OUT1 = "results/article_audit_stage1.jsonl"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "./qwen27b-mlx")
OUT2 = "results/article_audit_judge" + ("" if "qwen" in JUDGE_MODEL else "_" + os.path.basename(JUDGE_MODEL.rstrip("/"))) + ".jsonl"
JUDGE_CHARS = 3000

CODE_LINE_RE = re.compile(r"^\s*([{}();]|(def|class|import|from|return|const|let|var|function|public|private)\b|\$ |>>> |</?\w+>|\w+\(.*\)\s*;?\s*$)")
LIST_LINE_RE = re.compile(r"^\s*([-*•]|\d+[.)])\s+")
FOOTER_RE = re.compile(r"(subscribe|thanks for reading|leave a comment|newsletter|follow me|sign up|patreon|buy me a coffee|share this)", re.I)


def signals(r):
    t = r["text"]
    lines = [l for l in t.split("\n") if l.strip()]
    n = max(1, len(lines))
    words = re.findall(r"\b\w+\b", t)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if len(s.split()) >= 3]
    first_person = len(re.findall(r"\b(I|I'm|I've|I'd|my|me)\b", t))
    return {
        "id": r["id"], "source": r["source"], "host": r["url"].split("/")[2] if r["url"].count("/") >= 2 else "?",
        "title": r["title"], "chars": len(t), "words": len(words),
        "code_lines": round(sum(bool(CODE_LINE_RE.match(l)) for l in lines) / n, 3),
        "list_lines": round(sum(bool(LIST_LINE_RE.match(l)) for l in lines) / n, 3),
        "short_lines": round(sum(len(l.split()) < 6 for l in lines) / n, 3),
        "urls_per_1k_words": round(1000 * len(re.findall(r"https?://", t)) / max(1, len(words)), 2),
        "prose_sentences": len(sents),
        "first_person_per_1k": round(1000 * first_person / max(1, len(words)), 1),
        "footer": bool(FOOTER_RE.search(t[-600:])),
    }


def stage1():
    rows = [json.loads(l) for l in open(SRC)]
    out = [signals(r) for r in rows]
    with open(OUT1, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    n = len(out)
    def q(k):
        v = sorted(o[k] for o in out)
        return " / ".join(str(v[int(p * (n - 1))]) for p in (0.1, 0.25, 0.5, 0.75, 0.9))
    print(f"articles: {n}")
    for k in ("words", "code_lines", "list_lines", "short_lines", "urls_per_1k_words", "first_person_per_1k"):
        print(f"{k:22s} p10/25/50/75/90: {q(k)}")
    print(f"footer: {100 * sum(o['footer'] for o in out) / n:.1f}%")
    print(f"code-heavy (>15% code lines): {100 * sum(o['code_lines'] > 0.15 for o in out) / n:.1f}%")
    print(f"list-heavy (>40% list lines): {100 * sum(o['list_lines'] > 0.4 for o in out) / n:.1f}%")
    print(f"short (<300 words): {100 * sum(o['words'] < 300 for o in out) / n:.1f}%")
    by_host = Counter()
    code_host = Counter()
    for o in out:
        by_host[o["host"]] += 1
        code_host[o["host"]] += o["code_lines"] > 0.15
    print("code-heavy share by top host:")
    for h, c in by_host.most_common(15):
        print(f"  {h:32s} {c:5d}  code-heavy {100 * code_host[h] / c:.0f}%")


JUDGE_PROMPT = """You are curating a corpus of human writing. A model will be fine-tuned on it to learn to write like a real person rather than like an AI. Judge this article excerpt.

Scores 1-5:
- voice: does it read like a distinct person wrote it (opinions, specific experiences, natural rhythm, personality)? 1 = generic/corporate/press-release; 5 = strong individual voice.
- prose_quality: coherent, well-written paragraphs? 1 = code/commands, link lists, fragments, SEO filler; 5 = excellent prose.
- prose_share: how much of it is running prose (not code, tables, bullet dumps, quotes of others)? 1 = almost none; 5 = nearly all.

Also: genre (one of: essay, opinion, personal_story, analysis, news, tutorial, listicle, announcement, newsletter_roundup, interview, other),
include: true if this is good material for teaching human-sounding writing, and a reason of at most 12 words.

TITLE: {title}
EXCERPT:
<<<{text}>>>

Reply with only JSON: {{"voice": n, "prose_quality": n, "prose_share": n, "genre": "...", "include": true/false, "reason": "..."}}"""


def judge(n_arg, seed):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    rows = [json.loads(l) for l in open(SRC)]
    random.Random(seed).shuffle(rows)
    try:
        done = {json.loads(l)["id"] for l in open(OUT2)}
    except FileNotFoundError:
        done = set()
    todo = [r for r in rows if r["id"] not in done]
    if n_arg != "all":
        todo = todo[: int(n_arg)]
    model, tokenizer = load(JUDGE_MODEL)
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    with open(OUT2, "a") as f:
        for k, r in enumerate(todo, 1):
            text = r["text"][:JUDGE_CHARS]
            msgs = [{"role": "user", "content": JUDGE_PROMPT.format(title=r["title"], text=text)}]
            prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
            out = generate(model, tokenizer, prompt=prompt, max_tokens=120, sampler=sampler, verbose=False)
            m = re.search(r"\{.*\}", out, re.S)
            try:
                v = json.loads(m.group(0)) if m else {"parse_error": out}
            except json.JSONDecodeError:
                v = {"parse_error": out}
            v["id"] = r["id"]
            f.write(json.dumps(v) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"{k}/{len(todo)}  {el / k:.1f}s/article  eta {(len(todo) - k) * el / k / 3600:.1f}h", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "judge":
        judge(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        stage1()
