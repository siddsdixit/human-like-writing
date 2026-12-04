import json
from mlx_lm import load, generate

with open("baseline_samples.json") as f:
    baseline = json.load(f)
baseline_ids = [r["id"] for r in baseline]

with open("data/finetune_val.jsonl") as f:
    finetune = [json.loads(l) for l in f]
with open("data/dataset/val.jsonl") as f:
    dataset = [json.loads(l) for l in f]

id_to_index = {meta["id"]: i for i, meta in enumerate(dataset)}

model, tokenizer = load("./qwen27b-mlx", adapter_path="./adapters")

results = []
for target_id in baseline_ids:
    i = id_to_index[target_id]
    rec = finetune[i]
    meta = dataset[i]
    messages = rec["messages"][:2]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    out = generate(model, tokenizer, prompt=prompt, max_tokens=600, verbose=False)
    results.append({
        "id": meta["id"],
        "neutral_input": rec["messages"][1]["content"],
        "human_reference": meta["styled"],
        "adapted_model_output": out,
    })
    print(f"done {meta['id']}")

with open("adapted_samples.json", "w") as f:
    json.dump(results, f, indent=2)
print("wrote adapted_samples.json")
