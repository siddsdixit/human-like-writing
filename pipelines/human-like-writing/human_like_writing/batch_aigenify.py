"""Two-phase batch (async, discounted) version of aigenify.py's topic
extraction + generation, via OpenRouter's Batch API
(https://openrouter.ai/api/v1/batches) instead of live synchronous calls.

Motivation: processing the full 24,606-chunk corpus synchronously would
take hours (few requests/sec even with retries) at live per-token pricing.
OpenRouter's batch API runs on a best-effort <=24h completion window at a
~30% discount on models that support it (e.g. deepseek/deepseek-v4.1-flash
via DeepInfra: model id "deepseek/deepseek-v4.1-flash:batch").

The batch API processes all requests in a submission independently and in
parallel -- it has no notion of "step 2 depends on step 1's output" within
one submission. Since this pipeline's per-record work is two sequential
calls (extract a topic from human text, then generate AI text from that
topic), this needs two separate batch submissions run one after the other:

  phase 1 ("topics"): one batch request per record, TOPIC_SYSTEM_PROMPT
                       against record["text"] -> topic
  phase 2 ("generate"): one batch request per record, GENERATE_SYSTEM_PROMPT
                         against phase 1's topic -> ai text

Each subcommand submits its batch, polls until done, and writes results
keyed by the same `custom_id` (the record's original `id`) so phase 2 can
look up phase 1's topic per record and the final `combine` step can zip
{id, human, topic, ai} back together -- same output shape as aigenify.py's
{id, human, ai, topic, source}.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

from .aigenify import TOPIC_SYSTEM_PROMPT, GENERATE_SYSTEM_PROMPT
from .flatten_pairs import FLATTEN_SYSTEM_PROMPT, too_similar

_API_BASE = "https://openrouter.ai/api/v1"
_POLL_INTERVAL = 20


def _make_client() -> httpx.Client:
    import ssl

    return httpx.Client(
        base_url=_API_BASE,
        headers={
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "Content-Type": "application/json",
        },
        timeout=60,
        verify=ssl.create_default_context(),
    )


def submit_batch(client, model, requests_body):
    resp = client.post("/batches", json={
        "endpoint": "/v1/chat/completions",
        "model": model,
        "requests": requests_body,
    })
    resp.raise_for_status()
    return resp.json()


def poll_batch(client, batch_id, quiet=False):
    while True:
        resp = client.get(f"/batches/{batch_id}")
        resp.raise_for_status()
        data = resp.json()
        status = data["status"]
        counts = data.get("request_counts") or {}
        if not quiet:
            print(f"[{batch_id}] status={status} "
                  f"completed={counts.get('completed', 0)}/{counts.get('total', '?')} "
                  f"failed={counts.get('failed', 0)}", file=sys.stderr)
        if status in ("completed", "failed", "expired", "cancelled"):
            return data
        time.sleep(_POLL_INTERVAL)


def fetch_results(client, batch_data):
    """Batch results may be inline (`results`) or behind a file/URL depending
    on provider; handle the inline case (confirmed shape from OpenRouter)."""
    if batch_data.get("results") is not None:
        return batch_data["results"]
    # Some providers return a results_url instead of inlining; support both.
    results_url = batch_data.get("results_url") or batch_data.get("output_file_url")
    if results_url:
        resp = httpx.get(results_url, timeout=60)
        resp.raise_for_status()
        return [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    raise RuntimeError(f"No results found on completed batch: {json.dumps(batch_data)[:500]}")


def cmd_topics(args):
    client = _make_client()
    with args.infile.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        records = records[:args.limit]

    requests_body = [
        {
            "custom_id": r["id"],
            "body": {
                "messages": [
                    {"role": "system", "content": TOPIC_SYSTEM_PROMPT},
                    {"role": "user", "content": r["text"]},
                ],
                "max_tokens": 150,
            },
        }
        for r in records
    ]
    print(f"Submitting {len(requests_body)} topic-extraction requests...", file=sys.stderr)
    batch = submit_batch(client, args.model, requests_body)
    print(f"Batch id: {batch['id']}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"batch_id": batch["id"], "model": args.model}), encoding="utf-8")
    print(f"Saved batch id to {args.out}. Run `poll --batch-file {args.out}` to wait for it.", file=sys.stderr)


def cmd_generate(args):
    client = _make_client()
    with args.topics.open(encoding="utf-8") as f:
        topics_by_id = {json.loads(line)["id"]: json.loads(line)["topic"] for line in f if line.strip()}
    if args.limit:
        topics_by_id = dict(list(topics_by_id.items())[:args.limit])

    requests_body = [
        {
            "custom_id": rid,
            "body": {
                "messages": [
                    {"role": "system", "content": GENERATE_SYSTEM_PROMPT},
                    {"role": "user", "content": topic},
                ],
                "max_tokens": args.max_tokens,
            },
        }
        for rid, topic in topics_by_id.items()
    ]
    print(f"Submitting {len(requests_body)} generation requests...", file=sys.stderr)
    batch = submit_batch(client, args.model, requests_body)
    print(f"Batch id: {batch['id']}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"batch_id": batch["id"], "model": args.model}), encoding="utf-8")
    print(f"Saved batch id to {args.out}. Run `poll --batch-file {args.out}` to wait for it.", file=sys.stderr)


def cmd_flatten(args):
    """Submit the fact-preserving flatten pass (human -> generic AI-sounding
    rewrite of the same content) as one batch, single call per record --
    unlike topics/generate, this is not a two-phase pipeline."""
    client = _make_client()
    with args.infile.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        records = records[:args.limit]

    requests_body = [
        {
            "custom_id": r["id"],
            "body": {
                "messages": [
                    {"role": "system", "content": FLATTEN_SYSTEM_PROMPT},
                    {"role": "user", "content": r["text"]},
                ],
                "max_tokens": args.max_tokens,
            },
        }
        for r in records
    ]
    print(f"Submitting {len(requests_body)} flatten requests...", file=sys.stderr)
    batch = submit_batch(client, args.model, requests_body)
    print(f"Batch id: {batch['id']}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"batch_id": batch["id"], "model": args.model}), encoding="utf-8")
    print(f"Saved batch id to {args.out}. Run `poll --batch-file {args.out} --field-name ai` to wait for it.",
          file=sys.stderr)


def cmd_combine_flatten(args):
    """Zip raw chunks + flatten results into aigenify.py's output shape,
    applying the same too-similar guard as flatten_pairs.py (reject outputs
    that are near-copies of the source instead of genuine rewrites)."""
    with args.raw.open(encoding="utf-8") as f:
        raw_by_id = {json.loads(line)["id"]: json.loads(line) for line in f if line.strip()}
    with args.ai.open(encoding="utf-8") as f:
        ai_by_id = {json.loads(line)["id"]: json.loads(line)["ai"] for line in f if line.strip()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rejected = 0
    with args.out.open("w", encoding="utf-8") as fout:
        for rid, flattened in ai_by_id.items():
            if rid not in raw_by_id:
                continue
            record = raw_by_id[rid]
            if too_similar(flattened, record["text"], args.similarity_threshold):
                rejected += 1
                print(f"Rejected (too similar to source): {rid}", file=sys.stderr)
                continue
            fout.write(json.dumps({
                "id": rid,
                "human": record["text"],
                "ai": flattened,
                "topic": "",
                "source": {k: v for k, v in record.items() if k not in ("id", "text")},
            }, ensure_ascii=False) + "\n")
            written += 1
    print(f"Combined {written} records ({rejected} rejected as too-similar) -> {args.out}", file=sys.stderr)


def cmd_poll(args):
    client = _make_client()
    meta = json.loads(args.batch_file.read_text(encoding="utf-8"))
    batch_data = poll_batch(client, meta["batch_id"])
    if batch_data["status"] != "completed":
        print(f"Batch ended with status={batch_data['status']}: "
              f"{json.dumps(batch_data.get('error'))}", file=sys.stderr)
        return 1

    results = fetch_results(client, batch_data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fout:
        errors = 0
        for item in results:
            custom_id = item.get("custom_id")
            response = item.get("response") or {}
            body = response.get("body") or {}
            choices = body.get("choices") or []
            if item.get("error") or not choices:
                errors += 1
                print(f"Error on {custom_id}: {item.get('error')}", file=sys.stderr)
                continue
            content = choices[0]["message"]["content"].strip()
            fout.write(json.dumps({"id": custom_id, args.field_name: content}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(results) - errors} results ({errors} errors) -> {args.out}", file=sys.stderr)
    return 0


def cmd_combine(args):
    with args.raw.open(encoding="utf-8") as f:
        raw_by_id = {json.loads(line)["id"]: json.loads(line) for line in f if line.strip()}
    with args.topics.open(encoding="utf-8") as f:
        topics_by_id = {json.loads(line)["id"]: json.loads(line)["topic"] for line in f if line.strip()}
    with args.ai.open(encoding="utf-8") as f:
        ai_by_id = {json.loads(line)["id"]: json.loads(line)["ai"] for line in f if line.strip()}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w", encoding="utf-8") as fout:
        for rid, topic in topics_by_id.items():
            if rid not in ai_by_id or rid not in raw_by_id:
                continue
            record = raw_by_id[rid]
            fout.write(json.dumps({
                "id": rid,
                "human": record["text"],
                "ai": ai_by_id[rid],
                "topic": topic,
                "source": {k: v for k, v in record.items() if k not in ("id", "text")},
            }, ensure_ascii=False) + "\n")
            written += 1
    print(f"Combined {written} records -> {args.out}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_topics = sub.add_parser("topics", help="Submit phase-1 topic-extraction batch")
    p_topics.add_argument("--in", dest="infile", type=Path, required=True)
    p_topics.add_argument("--out", type=Path, required=True, help="Where to save the batch id")
    p_topics.add_argument("--model", default="deepseek/deepseek-v4.1-flash:batch")
    p_topics.add_argument("--limit", type=int)
    p_topics.set_defaults(func=cmd_topics)

    p_gen = sub.add_parser("generate", help="Submit phase-2 generation batch")
    p_gen.add_argument("--topics", type=Path, required=True, help="Phase-1 results ({id, topic} JSONL)")
    p_gen.add_argument("--out", type=Path, required=True, help="Where to save the batch id")
    p_gen.add_argument("--model", default="deepseek/deepseek-v4.1-flash:batch")
    p_gen.add_argument("--max-tokens", type=int, default=1100)
    p_gen.add_argument("--limit", type=int)
    p_gen.set_defaults(func=cmd_generate)

    p_poll = sub.add_parser("poll", help="Poll a submitted batch until done, write results JSONL")
    p_poll.add_argument("--batch-file", type=Path, required=True, help="File saved by topics/generate")
    p_poll.add_argument("--out", type=Path, required=True)
    p_poll.add_argument("--field-name", default="topic", choices=["topic", "ai"],
                         help="What to call the extracted text field in --out")
    p_poll.set_defaults(func=cmd_poll)

    p_combine = sub.add_parser("combine", help="Zip raw/topics/ai results into aigenify.py's output shape")
    p_combine.add_argument("--raw", type=Path, required=True, help="Original {id, text} input")
    p_combine.add_argument("--topics", type=Path, required=True, help="Phase-1 {id, topic} results")
    p_combine.add_argument("--ai", type=Path, required=True, help="Phase-2 {id, ai} results")
    p_combine.add_argument("--out", type=Path, required=True)
    p_combine.set_defaults(func=cmd_combine)

    p_flatten = sub.add_parser("flatten", help="Submit fact-preserving flatten batch (single phase)")
    p_flatten.add_argument("--in", dest="infile", type=Path, required=True)
    p_flatten.add_argument("--out", type=Path, required=True, help="Where to save the batch id")
    p_flatten.add_argument("--model", default="deepseek/deepseek-v4.1-flash:batch")
    p_flatten.add_argument("--max-tokens", type=int, default=1400)
    p_flatten.add_argument("--limit", type=int)
    p_flatten.set_defaults(func=cmd_flatten)

    p_combine_flatten = sub.add_parser("combine-flatten",
                                        help="Zip raw chunks + flatten results, apply too-similar guard")
    p_combine_flatten.add_argument("--raw", type=Path, required=True, help="Original {id, text} input")
    p_combine_flatten.add_argument("--ai", type=Path, required=True, help="Flatten {id, ai} results")
    p_combine_flatten.add_argument("--out", type=Path, required=True)
    p_combine_flatten.add_argument("--similarity-threshold", type=float, default=0.15)
    p_combine_flatten.set_defaults(func=cmd_combine_flatten)

    args = parser.parse_args(argv)
    if not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("OPENROUTER_API_KEY is not set.")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
