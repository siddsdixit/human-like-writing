"""Build fact-preserving (flattened-ai, human) pairs -- the complement to
aigenify.py's topic-matched pairs.

Why: the 2026-10-01 data audit found only ~12% of topic-matched (ai, human)
pairs are plausible rewrites of each other (judge's content_match >= 4).
The topic-matched method is good at teaching "sound human, not AI" in
general, but it never rewards keeping the input's specific facts, because
the human target was never derived from the AI input's content. v1's
original flatten-then-restore method had the opposite problem (it taught
echoing the training-time flattening transform, not genuine rewriting).

This module keeps v2's fix (train on a *different* model family's AI text,
never the model being trained) while reintroducing fact-preservation:
one LLM call flattens each human chunk into generic, AI-sounding prose
that keeps every fact/name/number, and we pair (flattened, human) --
same direction as every other pair in this pipeline: {"ai": ..., "human": ...}.

Guard against the v1 failure: reject (flatten() output) that is too close
to the original (checked by word-level Jaccard overlap of 8-grams) --
those would still teach echo rather than rewrite. Logged and skipped, not
silently kept.
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .aigenify import _BACKENDS

FLATTEN_SYSTEM_PROMPT = (
    "Rewrite the following text in a flat, generic, AI-assistant style: neutral tone, "
    "plain sentence structure, no personality or rhetorical flourishes, no first-person "
    "anecdotes reframed as third-person summary where needed. Keep every fact, number, "
    "name, date, and claim from the original -- do not add, drop, or invent any content, "
    "only change the voice and phrasing. Output only the rewritten text, no commentary."
)


def _shingles(text: str, n: int = 4) -> set:
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def too_similar(a: str, b: str, threshold: float = 0.15) -> bool:
    """Jaccard overlap of 4-word shingles; high overlap means `a` is close
    to copying `b` rather than genuinely rephrasing it (the v1 failure).
    4-grams (not 8) so a near-copy with scattered word swaps still shows
    high overlap on the many 4-word windows it leaves untouched."""
    sa, sb = _shingles(a), _shingles(b)
    if not sa or not sb:
        return False
    return len(sa & sb) / len(sa | sb) > threshold


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="infile", type=Path, required=True,
                         help="JSONL with 'id' and 'text' fields (human chunks)")
    parser.add_argument("--out", type=Path, required=True,
                         help="Output JSONL of {id, human, ai, topic, source} records "
                              "(topic is empty string; kept for schema parity)")
    parser.add_argument("--backend", choices=sorted(_BACKENDS), default="openrouter")
    parser.add_argument("--model", default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--similarity-threshold", type=float, default=0.35)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sleep", type=float, default=0.3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    backend = _BACKENDS[args.backend]
    model = args.model or backend["default_model"]
    backend_fn = backend["fn"]

    if not os.environ.get(backend["env"]):
        parser.error(f"{backend['env']} is not set.")

    if args.provider:
        if args.backend != "openrouter":
            parser.error("--provider is only supported with --backend openrouter")
        providers = [p.strip() for p in args.provider.split(",") if p.strip()]
        import random

        def call(system, user, model):
            return backend_fn(system, user, model, provider=random.choice(providers))
    else:
        call = backend_fn

    done_ids = set()
    if args.resume and args.out.exists():
        with args.out.open(encoding="utf-8") as fdone:
            for line in fdone:
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["id"])
        print(f"Resuming: {len(done_ids)} records already done, skipping them", file=sys.stderr)

    with args.infile.open(encoding="utf-8") as fin:
        records = [json.loads(line) for line in fin if line.strip()]
    todo = [r for r in records if r["id"] not in done_ids]
    if args.limit:
        todo = todo[:args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    processed = 0
    errors = 0
    rejected_similar = 0
    write_lock = threading.Lock()

    def process_one(record):
        human_text = record["text"]
        flattened = call(FLATTEN_SYSTEM_PROMPT, human_text, model)
        return record, flattened

    def write_result(record, flattened, fout):
        nonlocal rejected_similar
        if too_similar(flattened, record["text"], args.similarity_threshold):
            rejected_similar += 1
            print(f"Rejected (too similar to source): {record['id']}", file=sys.stderr)
            return False
        fout.write(json.dumps({
            "id": record["id"],
            "human": record["text"],
            "ai": flattened,
            "topic": "",
            "source": {k: v for k, v in record.items() if k not in ("id", "text")},
        }, ensure_ascii=False) + "\n")
        fout.flush()
        return True

    with args.out.open(mode, encoding="utf-8") as fout:
        if args.workers <= 1:
            for record in todo:
                try:
                    record, flattened = process_one(record)
                except Exception as exc:
                    print(f"Error on {record['id']}: {exc}", file=sys.stderr)
                    errors += 1
                    continue
                if write_result(record, flattened, fout):
                    processed += 1
                time.sleep(args.sleep)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(process_one, r): r for r in todo}
                for future in as_completed(futures):
                    record = futures[future]
                    try:
                        record, flattened = future.result()
                    except Exception as exc:
                        print(f"Error on {record['id']}: {exc}", file=sys.stderr)
                        errors += 1
                        continue
                    with write_lock:
                        if write_result(record, flattened, fout):
                            processed += 1
    print(f"Generated {processed} fact-preserving pairs "
          f"({errors} errors, {rejected_similar} rejected as too-similar) -> {args.out}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
