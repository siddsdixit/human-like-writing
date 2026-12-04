#!/bin/bash
set -e
cd "$(dirname "$0")"
source mlx-env/bin/activate
mlx_lm.lora \
  --model ./qwen27b-mlx \
  --train \
  --data ./mlx_data_v3 \
  --iters 2000 \
  --batch-size 1 \
  --num-layers 8 \
  --max-seq-length 3072 \
  --grad-checkpoint \
  --adapter-path ./adapters_v4_fullcorpus
