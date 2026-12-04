#!/bin/bash
# Runs the entire remaining pipeline unattended, once all 3 aigenify processes
# have finished: merge+dedupe -> build-dataset -> LoRA training -> echo-test.
# Safe to run only after confirming PIDs 52915, 56151, 57287 have all exited.
set -e
cd "$(dirname "$0")"
source mlx-env/bin/activate

echo "=== Step 1: merge + dedupe ==="
python3 -c "
import json

files = [
    'data/corrected_pairs_qwen_corpus_v4flash.jsonl',
    'data/corrected_pairs_qwen_corpus_v4flash_supp.jsonl',
    'data/corrected_pairs_qwen_corpus_v4flash_third.jsonl',
]
seen = set()
merged = []
for fpath in files:
    try:
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r['id'] not in seen:
                    seen.add(r['id'])
                    merged.append(r)
    except FileNotFoundError:
        pass

print(f'merged+deduped: {len(merged)} unique records')
with open('data/corrected_pairs_qwen_corpus_v4flash.jsonl', 'w') as f:
    for r in merged:
        f.write(json.dumps(r, ensure_ascii=False) + chr(10))
print('wrote final merged corpus -> data/corrected_pairs_qwen_corpus_v4flash.jsonl')
"

echo "=== Step 2: build train/val dataset ==="
python3 scratch_build_dataset_v3.py

echo "=== Step 3: LoRA training (this will take a while) ==="
bash run_v4_training.sh

echo "=== Step 4: echo-test ==="
python3 run_v4_echo_test.py

echo "=== PIPELINE COMPLETE ==="
