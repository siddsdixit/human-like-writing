# Human-like AI writing

Fine-tuning Qwen3.8-27B (LoRA, on Apple MLX) to rewrite AI-generated text so it reads as human-written, and an honest record of how that went: eight adapter versions, a rented-GPU detour, and an evaluation that ends in a negative result.

## Result in brief

- **v8 finished:** 13,224 micro-batches (3,306 optimizer updates) at a 4,096-token context, about 38 hours on one laptop.
- **Checkpoint selection:** three v8 checkpoints (steps 1,652, 3,304, 9,912) are statistically tied under a Gemini pairwise judge on 100 held-out examples.
- **Against the unadapted base model, v8 @ 9,912 loses 22 to 58** (20 ties) on the same judge, and splits with v6 @ 750 (36 to 25, 37 ties).
- **Why:** fact recall rose from 0.940 to 0.973, but by copying the source (51% of outputs heavily overlap it, against 29% for base).
- **Caveats:** the judge is another LLM, and a stylometry check still favors the adapters over base. A blind human read has not been done.

## Start here

| What | Where |
| --- | --- |
| 25-slide presentation | `presentation/human-like-writing-journey.pptx` |
| Long-form write-up, with a two-part build log | `writing/` |
| Dated technical log and decisions | `CONTEXT.md` |
| Experiment narrative and evaluation numbers | `EXPERIMENTS.md`, `EVALUATION_SUMMARY.md` |
| Teaching notes on LoRA, from v1 to v4 | `pipelines/human-like-writing/LORA_FINETUNING_COURSE.md` |

## Code

- `pipelines/human-like-writing/human_like_writing/`: the data pipeline (corpus fetch, domain filter, neutralize, dataset build, evaluation, stylometry) with tests in `tests/`.
- `evaluate_v8.py`, `select_checkpoint.py`, `patch_loops.py`: the held-out evaluation, the selection method (gates, Gemini pairwise judge, loop guard) and the repetition-penalty fix.
- `cloud/`: scripts and a handoff for the rented-GPU attempt, which produced no model.
- `experiments/mlx_checkpointing/`: the recurrent-checkpointing patch that made 4,096-token training possible locally.

## Not included, and why

Model weights, LoRA adapters, training data and the web-scraped article corpus (size, and third-party text), raw evaluation outputs (they contain third-party article text), and the author's own article drafts. Several scripts reference local paths under `/Users/sdixit/`. Pod IPs, ports and IDs were removed from the cloud notes.

## License

No license has been chosen yet, so all rights are reserved until one is added.
