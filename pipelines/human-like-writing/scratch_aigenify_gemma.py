import json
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

model, tokenizer = load("./gemma31b-mlx")

def ask(system, user, max_tokens=300):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False).strip()

results = []
with open("aigenify_test_input.jsonl") as f:
    records = [json.loads(l) for l in f]

for r in records:
    human_text = r["text"]
    topic = ask(TOPIC_SYSTEM_PROMPT, human_text, max_tokens=150)
    ai_text = ask(GENERATE_SYSTEM_PROMPT, topic, max_tokens=500)
    results.append({
        "id": r["id"],
        "human": human_text,
        "topic": topic,
        "ai": ai_text,
    })
    print(f"done {r['id']}  (topic: {topic[:80]}...)")

with open("aigenify_test_output_gemma.jsonl", "w") as f:
    for rec in results:
        f.write(json.dumps(rec) + "\n")
print(f"wrote {len(results)} pairs to aigenify_test_output_gemma.jsonl")
