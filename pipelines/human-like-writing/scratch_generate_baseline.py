import json
from mlx_lm import load, generate

INDICES = [3, 1, 7, 4, 6]

with open("data/finetune_val.jsonl") as f:
    finetune = [json.loads(l) for l in f]
with open("data/dataset/val.jsonl") as f:
    dataset = [json.loads(l) for l in f]

model, tokenizer = load("./qwen27b-mlx")

results = []
for i in INDICES:
    rec = finetune[i]
    meta = dataset[i]
    messages = rec["messages"][:2]  # system + user only, model produces assistant turn
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    out = generate(model, tokenizer, prompt=prompt, max_tokens=600, verbose=False)
    results.append({
        "id": meta["id"],
        "neutral_input": rec["messages"][1]["content"],
        "human_reference": meta["styled"],
        "base_model_output": out,
    })
    print(f"done {meta['id']}")

with open("baseline_samples.json", "w") as f:
    json.dump(results, f, indent=2)
print("wrote baseline_samples.json")
