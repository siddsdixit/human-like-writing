#!/bin/zsh
# v6@750 on the same frozen 100 examples -> loop guard -> judge 0009912 vs base and vs v6@750 (cap $4)
cd /Users/sdixit/Documents/Human/Human/pipelines/human-like-writing
source ~/.zshrc
echo "=== gen v6_750 start $(date) ==="
./mlx-env/bin/python3 -u evaluate_v8.py adapters_v6_ckpt750 v8sel_v6_750 --limit 100 --max-tokens 1400 || { echo "GEN FAILED"; exit 1; }
echo "=== loop guard $(date) ==="
./mlx-env/bin/python3 -u patch_loops.py v6_750:adapters_v6_ckpt750
echo "=== judge $(date) ==="
V8_SEL_PREFIX=v8selg ./mlx-env/bin/python3 -u select_checkpoint.py compare 0009912:base 0009912:v6_750 --max-cost 4
echo "EXITCODE:$?"
