#!/usr/bin/env bash
cd /Users/sdixit/Documents/Human/Human/pipelines/human-like-writing
while ! grep -q "^EXITCODE" training_v8_selection_gen.log 2>/dev/null; do sleep 60; done
{
  echo "=== gates $(date) ==="
  ./mlx-env/bin/python3 select_checkpoint.py gates
  echo "=== judge dry-run (no paid calls) ==="
  ./mlx-env/bin/python3 select_checkpoint.py judge --dry-run
  echo "=== done $(date) ==="
} > results/v8_selection_gates_and_cost.txt 2>&1
