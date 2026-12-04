#!/usr/bin/env bash
set -euo pipefail
repo='/Users/sdixit/Documents/Human/Human/pipelines/human-like-writing'
while tmux has-session -t v8_legacy_eval 2>/dev/null; do sleep 30; done
cd "$repo"
./mlx-env/bin/python3 -u rewrite_article_v8.py > article_build_backwards_from_the_pain_v8_0001652.log 2>&1
open -a 'Visual Studio Code' "$repo/article_build_backwards_from_the_pain_v8_0001652.md"
