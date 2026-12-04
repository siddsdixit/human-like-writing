#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
adapters=(
  adapters_v4_final_2e5 adapters_v5_ckpt250 adapters_v6_ckpt250 adapters_v6_ckpt500
  adapters_v6_ckpt750 adapters_v6_ckpt1000 adapters_v6_ckpt1250
)
tags=(
  v8_legacy_v4 v8_legacy_v5_250 v8_legacy_v6_250 v8_legacy_v6_500
  v8_legacy_v6_750 v8_legacy_v6_1000 v8_legacy_v6_1250
)
for i in "${!adapters[@]}"; do
  adapter="${adapters[$i]}"
  tag="${tags[$i]}"
  printf 'Running: %s -> %s\n' "$adapter" "$tag"
  ./mlx-env/bin/python3 -u evaluate_v8.py "$adapter" "$tag" --limit 24 --max-tokens 1400
done
