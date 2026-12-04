"""Build the final train/valid MLX chat-format dataset for a training run,
combining one or more (ai, human) pair sources into one shuffled split.

Reuses the exact chat shape validated across v2-v6
(system prompt + user=ai + assistant=human), see scratch_build_dataset_v3.py.

Usage:
  python3 -m human_like_writing.build_mlx_dataset \
    --in results/v7_topic_matched_pairs.jsonl --in results/v7_flattened_pairs.jsonl \
    --out-dir mlx_data_v7 --val-frac 0.1 --seed 42
"""
import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = "Rewrite the following AI-generated text to sound genuinely human-written, not AI-generated."


def to_chat(rec, with_id=False):
    chat = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rec["ai"]},
            {"role": "assistant", "content": rec["human"]},
        ]
    }
    if with_id:
        # rec["id"] is the chunk id and is NOT unique across sources by
        # design (the same chunk appears once per pairing method); tag with
        # method so ids in train_with_ids/valid_with_ids are traceable.
        chat = {"id": f"{rec['_method']}:{rec['id']}", **chat}
    return chat


def write_jsonl(path: Path, recs, with_id=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(to_chat(r, with_id), ensure_ascii=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="infiles", type=Path, action="append", required=True,
                         help="One or more {id, ai, human, ...} JSONL sources; repeatable")
    parser.add_argument("--out-dir", type=Path, required=True,
                         help="Output dir, gets train.jsonl / valid.jsonl (+ *_with_ids.jsonl)")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seq-chars", type=int,
                         help="Drop records whose ai+human combined char length exceeds this "
                              "(rough proxy pre-tokenization; use tokenizer-based filtering for "
                              "an exact cutoff, this is just a cheap sanity filter)")
    args = parser.parse_args(argv)

    records = []
    seen_ids = set()
    per_source_counts = {}
    for infile in args.infiles:
        n_before = len(records)
        for line in infile.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Dedup within one source file only (resumed runs can leave
            # duplicate lines for the same id -- keep the first). Different
            # source files intentionally reuse the same chunk id for the
            # SAME chunk under a DIFFERENT pairing method (topic-matched vs
            # flattened) -- those are different training records and must
            # both be kept, so the key is (source file, id), not just id.
            key = (str(infile), rec["id"])
            if key in seen_ids:
                continue
            seen_ids.add(key)
            if args.max_seq_chars and len(rec["ai"]) + len(rec["human"]) > args.max_seq_chars:
                continue
            rec["_method"] = infile.stem  # e.g. "v7_topic_matched_pairs" / "v7_flattened_pairs"
            records.append(rec)
        per_source_counts[str(infile)] = len(records) - n_before

    random.Random(args.seed).shuffle(records)
    n_val = max(1, round(len(records) * args.val_frac))
    val_records = records[:n_val]
    train_records = records[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "train.jsonl", train_records, with_id=False)
    write_jsonl(args.out_dir / "valid.jsonl", val_records, with_id=False)
    write_jsonl(args.out_dir / "train_with_ids.jsonl", train_records, with_id=True)
    write_jsonl(args.out_dir / "valid_with_ids.jsonl", val_records, with_id=True)

    print(f"Sources: {per_source_counts}")
    print(f"Total: {len(records)} (train {len(train_records)}, valid {len(val_records)}) -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
