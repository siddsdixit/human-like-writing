"""Build (genuine-AI-text, human-text) pairs for the corrected training direction.

Corrects a mismatch discovered after the first Qwen3.8-27B fine-tune: the
original `neutralize` step pairs (LLM-flattened human text) -> (original
human text). That teaches "undo mechanical flattening," not "rewrite
genuinely AI-generated prose to sound human" -- the model echoed real
AI-written or human-written input verbatim when it did not look like its
training-time flattened pattern.

This module follows the HART dataset's "Type-3" construction (an LLM
writes fresh content from a topic/prompt derived from the human text, with
no access to the human original's phrasing or structure) and MAGE's
domain-matched generation: two independent, published AI-vs-human corpus
methodologies that both avoid paraphrase-compression for exactly this
reason. See EXPERIMENTS.md for the failure that motivated this module.

Two LLM calls per record:
  1. extract_topic   -- a one-line topic/subject description of the human
                         text (facts-free: no direct phrasing reused).
  2. generate_ai_text -- prompt an LLM to write freely about that topic,
                         with no access to the original text.

Output pairing for training: {"ai": <fresh AI writing>, "human": <original>}
-- the reverse of `neutralize`'s {"neutral", "styled"} naming, kept
distinct so the two pipelines are never accidentally mixed.
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TOPIC_SYSTEM_PROMPT = (
    "Describe the topic and key facts of the following text in one or two "
    "plain sentences, as if briefing someone who will write their own "
    "piece about the same subject. Do not reuse distinctive phrasing, "
    "sentence structure, or rhetorical style from the original -- state "
    "only the subject matter and factual content. Output only the "
    "topic description."
)

GENERATE_SYSTEM_PROMPT = (
    "Write a piece of text about the following topic. Write naturally and "
    "completely, the way you normally would -- do not try to sound human "
    "or avoid any particular style. Output only the piece, no headers or "
    "commentary."
)

_REQUEST_TIMEOUT = 60


def _anthropic_call(system: str, user: str, model: str) -> str:
    import anthropic

    client = anthropic.Anthropic(timeout=_REQUEST_TIMEOUT)
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()


def _http_client():
    # openai's default http client goes through `truststore`, which recurses
    # infinitely setting SSLContext.verify_mode on Python 3.14 (a known
    # truststore/cpython-3.14 incompatibility, unrelated to this project's
    # code). Passing a plain ssl.create_default_context() bypasses truststore
    # and avoids the RecursionError.
    import httpx
    import ssl

    return httpx.Client(verify=ssl.create_default_context())


def _openai_call(system: str, user: str, model: str) -> str:
    import openai

    client = openai.OpenAI(timeout=_REQUEST_TIMEOUT, max_retries=2, http_client=_http_client())
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return response.choices[0].message.content.strip()


def _openrouter_call(system: str, user: str, model: str, provider: str = None) -> str:
    import openai

    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        timeout=_REQUEST_TIMEOUT,
        max_retries=2,
        http_client=_http_client(),
    )
    extra_body = {}
    if provider:
        # Pin to one upstream provider (endpoint "tag", e.g. "open-inference/fp4")
        # since the same model can be served at wildly different prices across
        # providers -- unpinned requests may route to a much pricier endpoint.
        extra_body["provider"] = {"only": [provider], "allow_fallbacks": False}
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        extra_body=extra_body or None,
    )
    return response.choices[0].message.content.strip()


def _gemini_call(system: str, user: str, model: str) -> str:
    import requests

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    response = requests.post(
        url,
        params={"key": os.environ["GEMINI_API_KEY"]},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"parts": [{"text": user}]}],
        },
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


_BACKENDS = {
    "anthropic": {"fn": _anthropic_call, "default_model": "claude-sonnet-5", "env": "ANTHROPIC_API_KEY"},
    "openai": {"fn": _openai_call, "default_model": "gpt-5.6-luna", "env": "OPENAI_API_KEY"},
    "gemini": {"fn": _gemini_call, "default_model": "gemini-3.6-flash", "env": "GEMINI_API_KEY"},
    "openrouter": {"fn": _openrouter_call, "default_model": "deepseek/deepseek-v3.2", "env": "OPENROUTER_API_KEY"},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="infile", type=Path, required=True,
                         help="JSONL with 'id' and 'text' fields (real human source)")
    parser.add_argument("--out", type=Path, required=True,
                         help="Output JSONL of {id, human, ai, topic, source} records")
    parser.add_argument("--backend", choices=sorted(_BACKENDS), default="anthropic")
    parser.add_argument("--model", default=None)
    parser.add_argument("--provider", default=None,
                         help="openrouter only: pin to one or more upstream provider tags, "
                              "comma-separated (e.g. 'deepinfra/fp8,novita/fp8,digitalocean'). "
                              "With multiple tags, each call randomly picks one -- spreads load "
                              "across independent backends instead of all workers hammering "
                              "whichever single endpoint OpenRouter's default routing (or a lone "
                              "pinned tag) would otherwise concentrate on, which was found to "
                              "throttle hard under sustained concurrency.")
    parser.add_argument("--limit", type=int, help="Only process the first N records")
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    backend = _BACKENDS[args.backend]
    model = args.model or backend["default_model"]
    backend_fn = backend["fn"]

    if not os.environ.get(backend["env"]):
        parser.error(f"{backend['env']} is not set.")

    if args.provider and args.backend != "openrouter":
        parser.error("--provider is only supported with --backend openrouter")

    if args.provider:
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
    write_lock = threading.Lock()

    def process_one(record):
        human_text = record["text"]
        topic = call(TOPIC_SYSTEM_PROMPT, human_text, model)
        ai_text = call(GENERATE_SYSTEM_PROMPT, topic, model)
        return record, topic, ai_text

    def write_result(record, topic, ai_text, fout):
        fout.write(json.dumps({
            "id": record["id"],
            "human": record["text"],
            "ai": ai_text,
            "topic": topic,
            "source": {k: v for k, v in record.items() if k not in ("id", "text")},
        }, ensure_ascii=False) + "\n")
        fout.flush()

    with args.out.open(mode, encoding="utf-8") as fout:
        if args.workers <= 1:
            for record in todo:
                try:
                    record, topic, ai_text = process_one(record)
                except Exception as exc:
                    print(f"Error on {record['id']}: {exc}", file=sys.stderr)
                    errors += 1
                    continue
                write_result(record, topic, ai_text, fout)
                processed += 1
                time.sleep(args.sleep)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(process_one, r): r for r in todo}
                for future in as_completed(futures):
                    record = futures[future]
                    try:
                        record, topic, ai_text = future.result()
                    except Exception as exc:
                        print(f"Error on {record['id']}: {exc}", file=sys.stderr)
                        errors += 1
                        continue
                    with write_lock:
                        write_result(record, topic, ai_text, fout)
                        processed += 1
    print(f"Generated {processed} AI/human pairs ({errors} errors) -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
