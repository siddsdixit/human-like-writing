# v7 cloud training on RunPod

Goal: everything that can be prepared without a GPU is done before you ever
start paying for one, so the pod's clock only runs during real training.

## Status (fill in as each step completes)

- [x] Data audit (base Qwen judge on all 7,933 articles + Gemma cross-check) -- done 2026-10-01
- [x] Good-article pool extracted (4,424 articles, voice>=4 & include) -- `data/v7_good_articles_clean.jsonl`
- [x] Footer/byline stripping -- `human_like_writing/strip_footers.py`
- [x] Re-chunked at 4,096 chars -- `data/v7_chunks.jsonl` (15,131 chunks)
- [ ] Topic-matched pairs generated (background, resumable) -- `results/v7_topic_matched_pairs.jsonl`
- [ ] Fact-preserving (flattened) pairs generated (auto-starts after topic-matched) -- `results/v7_flattened_pairs.jsonl`
- [ ] Final MLX-format train/valid split built -- `mlx_data_v7/`
- [ ] RunPod account created, $25+ credit added
- [ ] Pod launched, training run, adapter fused + converted back
- [ ] v7 evaluated against v6 @ 750 (eval_checkpoint.py, run_v4_echo_test.py, /tmp/qc.py)

## 1. Before renting anything (no GPU needed, do this first)

```bash
cd pipelines/human-like-writing

# Check both generation passes (these were launched in the background on
# 2026-10-01 and run unattended; flatten auto-starts once topic-matched
# finishes -- see results/v7_gen_logs/*.log)
wc -l results/v7_topic_matched_pairs.jsonl results/v7_flattened_pairs.jsonl
tail -f results/v7_gen_logs/topic_matched.log   # Ctrl-C to stop watching, doesn't stop the job

# Once BOTH are done, build the final training split:
./mlx-env/bin/python3 -m human_like_writing.build_mlx_dataset \
  --in results/v7_topic_matched_pairs.jsonl \
  --in results/v7_flattened_pairs.jsonl \
  --out-dir mlx_data_v7 --val-frac 0.1 --seed 42
```

Expect roughly 15,000 topic-matched + up to 15,000 flattened pairs (minus
whatever the too-similar guard rejects) = up to ~30,000 total records,
versus v6's 5,779 (the fits-in-1024-tokens-only subset). This is the
dataset size and content-match fix the 2026-10-01 audit called for.

**Sanity-check before spending money:** read 20 random lines of each of
`mlx_data_v7/train.jsonl`'s `messages[1].content` (ai) /
`messages[2].content` (human) pairs. Confirm: no footers, no truncated
endings, flattened pairs keep concrete facts/numbers from their human side.

## 2. Rent the pod

- Go to https://www.runpod.io/console/pods, add $25+ credit.
- Pick **A100 80GB (Community Cloud)**, pod template "RunPod PyTorch 2.x"
  (has CUDA + PyTorch preinstalled; Unsloth installs cleanly on top).
- **80GB VRAM is a hard floor, not a comfort margin**: training itself (4-bit
  + LoRA at 4,096 tokens) only needs ~25-35GB, but the later fuse step
  (`convert_to_mlx.py fuse`) loads the FULL bf16 base weights to merge the
  adapter -- that alone is ~54GB. A 40GB card would train fine and then OOM
  at fuse time.
- **Container disk: 80GB** (not the 60GB originally noted here) -- the 4-bit
  base (~15GB), the fused bf16 checkpoint (~54GB), the LoRA adapter, and
  Python packages need to coexist on disk during the fuse step.
- Enable a volume if you want the environment to persist across stop/start
  (optional -- for a single run, ephemeral is fine and cheaper).

## 3. On the pod: one-time setup

```bash
pip install -U unsloth trl peft accelerate bitsandbytes datasets
```

## 4. Upload data, train

From your Mac:
```bash
scp -r mlx_data_v7 cloud/train_v7_runpod.py cloud/convert_to_mlx.py root@<POD_IP>:/workspace/
```

On the pod:
```bash
cd /workspace
python3 train_v7_runpod.py \
  --data-dir mlx_data_v7 --out-dir adapters_v7_cloud \
  --max-seq-length 4096 --iters 2000
```

**This script is new and has not been run end-to-end** (written and
syntax-checked 2026-10-01, no GPU available locally to verify). Before
trusting a long run: launch it, confirm training actually starts (loss
printing, GPU memory climbing in `nvidia-smi` in another pane) and let it
run ~50 steps (~5-10 min) before walking away. Watch for:
- OOM at `--batch-size 2`: drop to 1, raise `--grad-accum` to 4 to keep the
  same effective batch size.
- Unsloth/TRL version mismatches on `train_on_responses_only` or
  `cosine_with_min_lr` signatures -- these are recent APIs; pin working
  versions once confirmed and update this file.

Expected: 5-7 hours on an A100 for 2000 steps at 4,096 tokens (same step
count as the local v6 run, but every example's ending is intact this time
instead of only the 30% that fit in 1,024 tokens).

## 5. Bring the trained weights back to the Mac

On the pod (fuse LoRA into full weights, still on the pod -- avoids
re-downloading unquantized weights to a laptop):
```bash
python3 convert_to_mlx.py fuse \
  --adapter-dir adapters_v7_cloud/final_adapter \
  --out-dir qwen27b-v7-fused-hf
```

Then EITHER convert on the pod and download the (smaller, quantized) MLX
result, OR download the fused HF checkpoint and convert locally -- converting
on the pod is faster since it avoids moving ~50GB of bf16 weights:
```bash
python3 convert_to_mlx.py convert-to-mlx \
  --fused-dir qwen27b-v7-fused-hf --out-dir qwen27b-mlx-v7-fused
```
```bash
# from your Mac:
rsync -avP root@<POD_IP>:/workspace/qwen27b-mlx-v7-fused ./
```

**Read `cloud/convert_to_mlx.py`'s module docstring before this step** --
this produces a full fused MLX model, not a LoRA adapter compatible with
`adapters_v6_ckpt750/` etc. Point the eval harness at it as a full model
(`adapter_path=None`), not as an adapter on top of `./qwen27b-mlx`.

## 6. Stop the pod

**Stop (not just leave running) the instant training + conversion finish.**
RunPod bills by the second while a pod is running, whether or not anything
is happening on it.

## 7. Evaluate v7

```bash
./mlx-env/bin/python3 eval_checkpoint.py full:qwen27b-mlx-v7-fused v7
./mlx-env/bin/python3 run_v4_echo_test.py full:qwen27b-mlx-v7-fused results/ood_echo_test_v7.json
./mlx-env/bin/python3 /tmp/qc.py v7
```
(The `full:` prefix tells both scripts this is a standalone fused model, not
a LoRA adapter on `./qwen27b-mlx` -- see their 2026-10-01 updates.)
Compare against v6 @ 750 (the current best) on: stylometry, clean-output
rate, and the 8 concrete-detail-retention check on the user's real post.
