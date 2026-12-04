# Local MLX recurrent checkpointing experiment

**Current resume state and next-run instructions: [HANDOFF.md](HANDOFF.md).**
The 10-step standard-trainer smoke test has since passed; the prepared next
quality pilot has not started.

This opt-in patch splits the Qwen Gated DeltaNet recurrence into 32-token
checkpointed sections. Backpropagation recomputes intermediate operations within
each section. The recurrent state remains differentiable across every boundary;
this does not truncate the sequence or detach its gradients.

Installed MLX files and existing adapters are not modified. The patch applies
only in the process that imports and installs it. Tested with MLX 0.32.2 and
mlx-lm 0.31.3; it relies on a private mlx-lm helper and needs revalidation after
upgrading either package.

Run commands from `pipelines/human-like-writing`:

```sh
./mlx-env/bin/python3 experiments/mlx_checkpointing/check_gradients.py
./mlx-env/bin/python3 experiments/mlx_checkpointing/probe.py --length 2048 --steps 3
./mlx-env/bin/python3 experiments/mlx_checkpointing/probe.py --length 4096 --steps 3
```

The correctness check passed 32 comparisons of outputs, final recurrent states,
and gradients with the original recurrence. Cases cover float32/bfloat16,
scalar/vector gates, masks, grouped heads, and partial chunks. These are numerical
agreement tests with tolerances, not a claim of bitwise equality.

The full-model probe uses the local quantized 27B model, rank-16 LoRA on the last
8 layers, layer checkpointing, batch size 1, and AdamW. It checks all adapter
gradients for finite values and never saves adapters. Inputs are synthetic:
losses measure numerical execution only, not writing quality. Memory is capped
at 90 GiB with a 2 GiB allocator cache.

Confirmed results (three successful steps per length, all gradients finite):

| Tokens | Peak memory | Seconds per step |
| --- | --- | --- |
| 2,048 | 41.22 GiB | 17.7–18.3 |
| 4,096 | 68.03 GiB | 41.9–43.7 |

Active memory after each step stayed near 14.31 GiB. Unlike the normal mlx-lm
trainer, the probe does not compile the complete optimizer step. A subsequent
10-step compiled standard-trainer test on real data completed at 65.591 GB peak
and saved finite adapters. Real-data writing quality and long-run reliability
remain unverified. See the handoff for the full record.

For an opt-in standard trainer entry point, `train.py` accepts the normal
mlx-lm LoRA arguments plus `--delta-chunk-size` (default 32). Use a separate
configuration with a new adapter path when testing. Do not overwrite existing
adapters. The entry point passed the 10-step test; a full production run and
accumulation-4 execution still need verification.

The old project notes' diagnosis of a confirmed Metal buffer leak is not
established. Upstream issue 3539 was closed with a maintainer explanation about
training memory growth. This experiment targets activation memory, not a proven
Metal allocator defect. A matched unpatched control is needed to quantify the
patch's improvement independently of other probe settings.
