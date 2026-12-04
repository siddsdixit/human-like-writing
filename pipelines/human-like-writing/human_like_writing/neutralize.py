"""Strip styled text down to flat, neutral phrasing (build plan step 2).

Modes:
  --mock             pure-Python heuristic neutralization; no API calls.
                      Exercises the rest of the pipeline (pairing, dataset
                      building, fine-tune formatting) without cost or a key.
  --backend anthropic  (default) calls the Anthropic Messages API.
                      Requires ANTHROPIC_API_KEY.
  --backend openai    calls the OpenAI Chat Completions API.
                      Requires OPENAI_API_KEY.
  --backend gemini    calls the Gemini generateContent API.
                      Requires GEMINI_API_KEY.

Pass --workers N (N > 1) to fire live API calls concurrently instead of
one at a time; useful for backends/keys with headroom for higher
throughput.

The mock mode is not a substitute for the real model-based step when
actually building a training set — it's there so the pipeline plumbing is
testable offline.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

NEUTRALIZE_SYSTEM_PROMPT = (
    "You flatten text to plain, neutral phrasing for a style-transfer "
    "training pipeline. Preserve every fact, claim, and piece of "
    "information exactly. Remove voice: no rhetorical questions, no "
    "idioms, no emphasis, no personality, no rhythm, no varied sentence "
    "length. Use short, plain, declarative sentences. Do not add "
    "commentary, headers, or quotation marks around the output. Output "
    "only the neutralized text."
)

_CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "won't": "will not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "i'm": "I am", "it's": "it is", "that's": "that is",
    "there's": "there is", "you're": "you are", "we're": "we are",
    "they're": "they are", "i've": "I have", "we've": "we have",
    "i'll": "I will", "you'll": "you will",
}


def neutralize_mock(text: str) -> str:
    """Cheap heuristic stand-in for the LLM neutralization call."""
    out = text
    for contraction, expanded in _CONTRACTIONS.items():
        out = re.sub(rf"\b{re.escape(contraction)}\b", expanded, out, flags=re.IGNORECASE)
    out = re.sub(r"[!?]+", ".", out)           # drop emphasis/rhetorical punctuation
    out = re.sub(r"[—–]|--", ",", out)  # em/en dash -> comma
    out = re.sub(r"\.{2,}", ".", out)
    out = re.sub(r"[ \t]+", " ", out).strip()
    return out


_REQUEST_TIMEOUT = 60  # seconds; prevents indefinite hangs on a stuck connection


def neutralize_anthropic(text: str, model: str) -> str:
    import anthropic  # imported lazily so --mock never needs the dependency

    client = anthropic.Anthropic(timeout=_REQUEST_TIMEOUT)
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=NEUTRALIZE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()


def neutralize_openai(text: str, model: str) -> str:
    import openai  # imported lazily so --mock/--backend anthropic never need the dependency

    client = openai.OpenAI(timeout=_REQUEST_TIMEOUT, max_retries=2)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": NEUTRALIZE_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    return response.choices[0].message.content.strip()


def neutralize_gemini(text: str, model: str) -> str:
    import requests  # already a pipeline dependency

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    response = requests.post(
        url,
        params={"key": os.environ["GEMINI_API_KEY"]},
        json={
            "system_instruction": {"parts": [{"text": NEUTRALIZE_SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": text}]}],
        },
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


_BACKENDS = {
    "anthropic": {"fn": neutralize_anthropic, "default_model": "claude-sonnet-5", "env": "ANTHROPIC_API_KEY"},
    "openai": {"fn": neutralize_openai, "default_model": "gpt-5.6-luna", "env": "OPENAI_API_KEY"},
    "gemini": {"fn": neutralize_gemini, "default_model": "gemini-3.6-flash", "env": "GEMINI_API_KEY"},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="infile", type=Path, required=True,
                         help="JSONL with 'id' and 'text' fields (styled source)")
    parser.add_argument("--out", type=Path, required=True,
                         help="Output JSONL of {id, styled, neutral, source} records")
    parser.add_argument("--mock", action="store_true", help="Use the offline heuristic instead of calling an LLM")
    parser.add_argument("--backend", choices=sorted(_BACKENDS), default="anthropic",
                         help="Which API to call for real neutralization")
    parser.add_argument("--model", default=None,
                         help="Model to use for real neutralization (defaults to the backend's default model)")
    parser.add_argument("--limit", type=int, help="Only process the first N records")
    parser.add_argument("--sleep", type=float, default=0.5, help="Delay between live API calls (single-worker mode only)")
    parser.add_argument("--resume", action="store_true",
                         help="Skip records whose id is already in --out and append instead of overwriting")
    parser.add_argument("--workers", type=int, default=1,
                         help="Concurrent API calls for live (non-mock) neutralization. "
                              "Ignores --sleep when > 1.")
    args = parser.parse_args(argv)

    backend = _BACKENDS[args.backend]
    model = args.model or backend["default_model"]

    if not args.mock and not os.environ.get(backend["env"]):
        parser.error(f"{backend['env']} is not set. Pass --mock to test without an API key.")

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
    write_lock = threading.Lock()

    def neutralize_one(record):
        styled = record["text"]
        neutral = neutralize_mock(styled) if args.mock else backend["fn"](styled, model)
        return record, neutral

    with args.out.open(mode, encoding="utf-8") as fout:
        if args.mock or args.workers <= 1:
            for record in todo:
                try:
                    record, neutral = neutralize_one(record)
                except Exception as exc:
                    print(f"Error on {record['id']}: {exc}", file=sys.stderr)
                    errors += 1
                    continue
                fout.write(json.dumps({
                    "id": record["id"],
                    "styled": record["text"],
                    "neutral": neutral,
                    "source": {k: v for k, v in record.items() if k not in ("id", "text")},
                }, ensure_ascii=False) + "\n")
                fout.flush()
                processed += 1
                if not args.mock:
                    time.sleep(args.sleep)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(neutralize_one, r): r for r in todo}
                for future in as_completed(futures):
                    record = futures[future]
                    try:
                        record, neutral = future.result()
                    except Exception as exc:
                        print(f"Error on {record['id']}: {exc}", file=sys.stderr)
                        errors += 1
                        continue
                    with write_lock:
                        fout.write(json.dumps({
                            "id": record["id"],
                            "styled": record["text"],
                            "neutral": neutral,
                            "source": {k: v for k, v in record.items() if k not in ("id", "text")},
                        }, ensure_ascii=False) + "\n")
                        fout.flush()
                        processed += 1
    print(f"Neutralized {processed} records ({errors} errors) -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
