# Resume v8 local 4,096-token MLX training

Updated 2026-10-02 UTC (2026-10-01 Pacific).

## Current state

The local memory workaround is implemented and tested. The 10-step standard
trainer smoke run and the 8-micro-batch accumulation-4 check both completed
with exit code 0 and saved finite, changing adapter weights. The next
quality-pilot configuration and separate dataset are ready. **The next
2,000-micro-batch run was launched at 2026-10-01 23:08:31 Pacific and
deliberately stopped at micro-batch 20 before its first checkpoint.**

Work from `/Users/sdixit/Documents/Human/Human/pipelines/human-like-writing`.
Use `./mlx-env/bin/python3`. Installed versions: mlx 0.32.2, mlx-lm 0.31.3.

## What changed

`checkpoint_delta.py` replaces `gated_delta_ops` within the launching process.
It checkpoints the recurrent computation in 32-token sections, recomputing
intermediates during backpropagation. State stays differentiable between
sections; no gradient detachment or sequence truncation is introduced.
Installed MLX files and old adapters were not edited.

Always launch through `experiments/mlx_checkpointing/train.py`; a plain
`mlx_lm.lora` command does not install the workaround. Wrapper defaults are
32-token sections, 90 GiB allocation limit, and 2 GiB allocator cache.

Earlier CONTEXT entries overstated the evidence for a confirmed Metal buffer
leak and an absolute 1,024-token ceiling. Upstream issue 3539 was closed with a
maintainer explanation about training memory growth:
https://github.com/ml-explore/mlx/issues/3539#issuecomment-4445752643
This is an activation-checkpointing workaround, not a proven allocator fix.
No matched unpatched control was run, so exact memory savings are unknown.

## Verified results

- `check_gradients.py`: 32 output/state/gradient comparisons passed across
  float32/bfloat16, masks, scalar/vector gates, grouped heads, and partial chunks.
- Synthetic full-model probe: three steps at 2,048 tokens, peak 41.22 GiB;
  three at 4,096 tokens, peak 68.03 GiB. All adapter gradients finite.
- Standard compiled trainer: 10 steps on 32 long v7 training examples, with
  8 validation candidates; max sequence length 4,096, batch 1, accumulation 1,
  rank 16, scale 32, last 8 layers, constant LR 1e-5, prompt masking enabled.
- Smoke log: `experiments/mlx_checkpointing/smoke_4096.log`.
- Smoke output: `experiments/mlx_checkpointing/adapters_smoke_4096/`.
- Peak reported by trainer: 65.591 **GB** (decimal; distinct from probe GiB).
- Train loss: 1.195 at step 1, 2.220 at step 10, on different examples.
- Validation: 1.078 initially, 1.903 finally, with only 2 sampled batches per
  evaluation. This does not establish a quality improvement or a reliable trend.
- Checkpoints at 5 and 10 plus final adapter saved. All 124 tensors finite;
  all 124 changed from step 5 to step 10; final equals step 10 exactly.
- Accumulation-4 check: 8 micro-batches / 2 optimizer updates on the corrected
  dataset, successful at 4,096-token ceiling. Initial/final sampled validation
  loss 2.143 / 1.653; reported peak memory 34.841 GB because selected batches
  were shorter than the earlier stress-test batches. Checkpoints saved at 4 and
  8; all 124 tensors finite and changed from checkpoint 4 to 8; final equals
  checkpoint 8. Learning rate progressed from 1e-6 to 1.76e-6 after the second
  optimizer update, consistent with the warmup schedule.
- Long-run stability and generated writing quality remain open.

## Dataset correction and actual objective

The goal is natural rewriting that preserves meaning, names, numbers, claims,
point of view, and intent, with complete endings. Style and low loss alone are
insufficient; older adapters lost facts or produced loops/footers.

Audit of the OLD `mlx_data_v7/*_with_ids.jsonl` found:

- Training: 12,898 topic-matched plus 13,549 flattened pairs.
- Validation: 2,938 rows; 2,570 share a source chunk with training, 2,918 share
  a source article, and 2,578 have an identical target in training.
- Builder shuffled individual pairs before splitting, allowing paired variants
  and neighboring chunks of an article to cross the boundary.

NEW v8 dataset: `mlx_data_v8_factonly/`, built by `prepare_next_run.py` from
`results/v7_flattened_pairs.jsonl` only. This is the fact-preserving v7 source:
`flatten_pairs.py` instructed a different model to flatten each human target
into generic AI prose while retaining every fact, name, number, date, and claim.
Original datasets remain available.

- 13,225 train / 1,634 valid; 3,965 / 458 source articles.
- Deterministic article split using SHA256 with seed0 salt, approximately 90/10.
- Zero shared articles and zero normalized input/target texts across splits.
- Removed 1 overlength record, 68 train records whose text overlapped validation,
  172 duplicate train targets, and 3 duplicate validation targets.
- Exact local trainer tokenization checked; full chats fit within 4,096 tokens,
  with nonempty supervised answers. Longest train/valid chats: 3,675 / 3,639.
- `manifest.json` records source hash, counts, split rule, and system prompt.
- `*_with_ids.jsonl` retains source IDs and token lengths.
- New system prompt explicitly requests preservation and forbids added claims.
- The pair-generation objective is fact preservation; token and overlap checks
  verify structure, not whether the generator followed that instruction in every
  record. Audit a representative held-out sample before treating fidelity gains
  as established. The old weak topic-matched pairs are excluded.

## Next-run configuration

File: `lora_config_v8_local_4096.yaml`.

| Setting | Value |
| --- | --- |
| Model | Local base `qwen27b-mlx`, fresh adapter |
| Output | `adapters_v8_local_factonly` |
| Context / recurrent section | 4,096 / 32 tokens |
| Layer checkpointing | Enabled |
| Batch / accumulation | 1 / 4 |
| Iterations | 2,000 MLX micro-batches = 500 optimizer updates |
| LoRA | Last 8 layers; rank 16, scale 32, dropout 0 |
| Optimizer | AdamW |
| Learning rate | 1e-6 warmup start, 2e-5 peak, cosine to 2e-6 |
| Warmup config | 25; installed schedule joins cosine at index 26 |
| Cosine decay steps | 473, reaching 2e-6 at final update index 499 |
| Save / evaluate | Every 500 micro-batches = 125 updates |
| Validation / report | 64 batches / every 20 micro-batches |
| Prompt masking / seed | Enabled / 0 |

**Step counting differs from the cloud trainer:** local `iters` counts
micro-batches. Do not multiply local `iters` by accumulation when estimating
examples or duration. This pilot sees 2,000 examples, about 15.1% of the new
training set; it is not a full epoch or guaranteed convergence.

These are conservative starting settings, not empirically optimal parameters.
The smoke test deliberately used long examples. Benchmark representative new
data before projecting total runtime; accumulation does not make processing
the same number of examples four times faster.

## Resume sequence

1. Check the paths above and avoid overwriting any outputs from subsequent runs.
2. The accumulation-4 check has passed. The 2,000-micro-batch pilot was
   stopped at micro-batch 20 because it was too short to establish final model
   quality while still consuming substantial time. It completed initial 64-batch
   validation at 1.870; step-20 training loss was 1.838, peak memory 38.468 GB,
   and no checkpoint was saved. Its partial log is
   `training_v8_local_factonly.log`; no live tmux session remains.

   The launch command is retained for reference:

   ```sh
   ./mlx-env/bin/python3 -u experiments/mlx_checkpointing/train.py \
     --config lora_config_v8_local_4096.yaml \
     --delta-chunk-size 32 --memory-limit-gib 90 \
     > training_v8_local_factonly.log 2>&1
   ```

   The user requested setting parameters and saving a resume handoff; this
   longer run was not started in this session.
3. Evaluate saved candidates against base and v6@750 on the same fixed unseen
   inputs: required facts, additions/omissions, naturalness, loops, and complete
   endings. Existing `eval_checkpoint.py` hardcodes the old system prompt and
   a 500-token output cap: align the prompt with the new manifest and give long
   outputs enough generation budget before drawing conclusions. Ordinary
   trainer validation samples can vary between calls; use a fixed quality suite.
5. Choose by fidelity plus style and completeness. Do not choose solely by
   lowest loss or stylometry. Keep contentful quoted/protected spans intact;
   legitimate overlap is not automatically a rewriting failure.

The independent RunPod job was last checked earlier in this session at step 30;
its present state is unknown. See `cloud/HANDOFF_2026-10-02.md`. No cloud job was
stopped or modified during this local experiment.

## Current full v8 run

The branch is now consistently named **v8**. The short pilot above is retained
as history only. A one-epoch local run is active in tmux session
`v8_full_epoch`:

| Item | Value |
| --- | --- |
| Config | `lora_config_v8_full_epoch_4096.yaml` |
| Output | `adapters_v8_full_epoch/` |
| Log | `training_v8_full_epoch.log` |
| Micro-batches | 13,224 |
| Optimizer updates | 3,306 (accumulation 4) |
| Saves/evaluations | each 1,652 micro-batches (413 updates) |
| Initial 64-batch validation | loss 1.870, 117.915 seconds |

It uses the same proven 4,096-token process-local checkpointing wrapper and
90 GiB guard. Do not run generation evaluation concurrently with training.
After it finishes, evaluate every saved checkpoint using `evaluate_v8.py` and
compare with `results/v8_base_v8_eval.json`; follow with a representative
semantic review for facts, additions, omissions, endings, and repetition.

### Corrective fix: eager training steps

The first full-epoch launch was stopped before a training micro-batch completed.
Its upstream `mx.compile` call was recursively walking the graph for a long,
checkpointed 4,096-token example for over ten minutes. This was compiler work,
not an out-of-memory error or an adapter failure. `eager_trainer.py` now provides
a process-local equivalent of the upstream trainer without that compile wrapper;
`train.py` installs it by default (use `--compiled-steps` only to opt back in).

`v8_eager_longprobe_01` then completed exit 0 on the four longest training rows
(3,675, 3,149, 2,875, and 2,873 tokens) with accumulation 4, saved its adapter,
and reported 66.929 GB peak memory. Its 124 adapter tensors were finite. This is
the gate for the relaunched full v8 run.

### Post-run evaluation command

After `v8_full_epoch` exits, run this with no concurrent Metal workload:

```sh
./mlx-env/bin/python3 evaluate_v8_checkpoints.py adapters_v8_full_epoch --include-final
```

It evaluates every numbered saved adapter and the final adapter on the same
fixed 24-item article-disjoint v8 suite, creating symlink-only checkpoint views
under `results/v8_checkpoint_views/`. Compare its JSON outputs to
`results/v8_base_v8_eval.json`, then inspect representative generated texts.
