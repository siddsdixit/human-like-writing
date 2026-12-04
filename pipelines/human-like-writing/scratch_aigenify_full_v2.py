import json
import sys
import time
from mlx_lm import load, generate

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

# v2: full multi-source corpus (Substack+Medium+blog+LinkedIn), pre-chunked
# by chunk_corpus.py into <=4096-char paragraph-aligned pieces -- no length
# skip-filter needed here since chunking already guarantees every record
# fits (unlike v1's MAX_LEN=1800 skip against unchunked raw_filtered.jsonl).
IN_PATH = "data/raw_full_chunked.jsonl"
OUT_PATH = "data/corrected_pairs_qwen_corpus_v2.jsonl"  # AI side = Gemma, for Qwen's training
MODEL_PATH = "./gemma31b-mlx"
GENERATE_MAX_TOKENS = 1100  # scaled up from v1's 500, for 4096-char (~1000+ token) chunks vs v1's 1800-char cap

model, tokenizer = load(MODEL_PATH)

def ask(system, user, max_tokens=300):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False).strip()

done_ids = set()
try:
    with open(OUT_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                done_ids.add(json.loads(line)["id"])
    print(f"resuming: {len(done_ids)} already done", file=sys.stderr)
except FileNotFoundError:
    pass

with open(IN_PATH) as f:
    records = [json.loads(l) for l in f]

todo = [r for r in records if r["id"] not in done_ids]
print(f"total candidates: {len(todo)} (of {len(records)}, already-done excluded)", file=sys.stderr)

processed = 0
errors = 0
start = time.time()
with open(OUT_PATH, "a") as fout:
    for i, r in enumerate(todo):
        try:
            human_text = r["text"]
            topic = ask(TOPIC_SYSTEM_PROMPT, human_text, max_tokens=150)
            ai_text = ask(GENERATE_SYSTEM_PROMPT, topic, max_tokens=GENERATE_MAX_TOKENS)
        except Exception as exc:
            print(f"error on {r['id']}: {exc}", file=sys.stderr)
            errors += 1
            continue
        fout.write(json.dumps({
            "id": r["id"], "human": human_text, "ai": ai_text, "topic": topic,
        }, ensure_ascii=False) + "\n")
        fout.flush()
        processed += 1
        if processed % 20 == 0:
            elapsed = time.time() - start
            rate = processed / elapsed
            remaining = (len(todo) - processed) / rate if rate > 0 else 0
            print(f"progress: {processed}/{len(todo)} ({errors} errors), "
                  f"{elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining", file=sys.stderr)

print(f"done: {processed} processed, {errors} errors -> {OUT_PATH}", file=sys.stderr)
