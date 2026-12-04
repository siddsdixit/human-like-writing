import json
from mlx_lm import load, generate

SYSTEM_PROMPT = "Rewrite the following AI-generated text to sound genuinely human-written, not AI-generated."

print("loading model + adapters_v2...")
model, tokenizer = load("./qwen27b-mlx", adapter_path="./adapters_v2")

def rewrite(ai_text, max_tokens=700):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ai_text},
    ]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False).strip()

# --- Part A: held-out validation samples ---
with open("mlx_data_v2/valid.jsonl") as f:
    valid_records = [json.loads(l) for l in f][:5]

held_out_results = []
for i, rec in enumerate(valid_records):
    ai_text = rec["messages"][1]["content"]
    human_text = rec["messages"][2]["content"]
    out = rewrite(ai_text)
    held_out_results.append({
        "index": i,
        "ai_input": ai_text,
        "human_reference": human_text,
        "adapted_output": out,
    })
    print(f"held-out {i} done (ai_len={len(ai_text)}, human_len={len(human_text)}, out_len={len(out)})")

with open("results/held_out_v2_samples.json", "w") as f:
    json.dump(held_out_results, f, indent=2)

with open("eval_human_v2.jsonl", "w") as f:
    for r in held_out_results:
        f.write(json.dumps({"text": r["human_reference"]}) + "\n")
with open("eval_adapted_v2.jsonl", "w") as f:
    for r in held_out_results:
        f.write(json.dumps({"text": r["adapted_output"]}) + "\n")

# --- Part B: OOD echo test ---
with open("user_piece_input.json") as f:
    user_piece = json.load(f)["text"]

with open("fresh_topic_comparison.json") as f:
    fresh_topic = json.load(f)["topic_neutral_input"]

user_piece_out = rewrite(user_piece, max_tokens=900)
fresh_topic_out = rewrite(fresh_topic, max_tokens=500)

def echo_stats(input_text, output_text):
    in_len = len(input_text)
    out_len = len(output_text)
    # crude overlap: longest common substring ratio via simple check on first 200 chars match
    prefix_match = 0
    for a, b in zip(input_text, output_text):
        if a == b:
            prefix_match += 1
        else:
            break
    return {
        "input_len": in_len,
        "output_len": out_len,
        "len_ratio": round(out_len / in_len, 3) if in_len else None,
        "identical_prefix_chars": prefix_match,
        "near_identical": abs(in_len - out_len) < 0.05 * in_len and input_text[:300] == output_text[:300],
    }

ood_results = {
    "user_piece": {
        "input": user_piece,
        "output": user_piece_out,
        "stats": echo_stats(user_piece, user_piece_out),
    },
    "fresh_topic_remote_work": {
        "input": fresh_topic,
        "output": fresh_topic_out,
        "stats": echo_stats(fresh_topic, fresh_topic_out),
    },
}

with open("results/ood_echo_test_v2.json", "w") as f:
    json.dump(ood_results, f, indent=2)

print("\n=== OOD ECHO TEST RESULTS ===")
for key, r in ood_results.items():
    print(f"\n--- {key} ---")
    print("stats:", r["stats"])
    print("input  [:200]:", r["input"][:200])
    print("output [:200]:", r["output"][:200])

print("\nDone. Wrote results/held_out_v2_samples.json, eval_human_v2.jsonl, eval_adapted_v2.jsonl, results/ood_echo_test_v2.json")
