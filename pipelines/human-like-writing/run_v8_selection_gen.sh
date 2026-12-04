#!/usr/bin/env bash
# Frozen 100-example selection run: same ordering as the original 24-example
# suite (hash-sorted valid_with_ids.jsonl), so the first 24 rows are identical.
set -uo pipefail
cd /Users/sdixit/Documents/Human/Human/pipelines/human-like-writing
for spec in "results/v8_checkpoint_views/0001652 v8sel_0001652" \
            "results/v8_checkpoint_views/0003304 v8sel_0003304" \
            "results/v8_checkpoint_views/0009912 v8sel_0009912" \
            "none v8sel_base"; do
  set -- $spec
  echo "=== $2 start $(date) ==="
  ./mlx-env/bin/python3 -u evaluate_v8.py "$1" "$2" --limit 100 --max-tokens 1400 || echo "FAILED $2"
  echo "=== $2 done $(date) ==="
done
echo EXITCODE:$?
