import json
import random

SYSTEM_PROMPT = "Rewrite the following AI-generated text to sound genuinely human-written, not AI-generated."

with open("data/corrected_pairs_qwen_corpus_v4flash.jsonl") as f:
    records = [json.loads(l) for l in f]

random.seed(42)
random.shuffle(records)

n_val = max(1, round(len(records) * 0.1))
val_records = records[:n_val]
train_records = records[n_val:]

def to_chat(rec):
    return {
        "id": rec["id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rec["ai"]},
            {"role": "assistant", "content": rec["human"]},
        ],
    }

def write_jsonl(path, recs, with_id=True):
    with open(path, "w") as f:
        for r in recs:
            chat = to_chat(r)
            if not with_id:
                chat = {"messages": chat["messages"]}
            f.write(json.dumps(chat, ensure_ascii=False) + "\n")

write_jsonl("data/corrected_dataset_v3/train.jsonl", train_records)
write_jsonl("data/corrected_dataset_v3/valid.jsonl", val_records)

write_jsonl("mlx_data_v3/train.jsonl", train_records, with_id=False)
write_jsonl("mlx_data_v3/valid.jsonl", val_records, with_id=False)

print(f"train: {len(train_records)}, valid: {len(val_records)}, total: {len(records)}")
