# LoRA Fine-Tuning, Taught by a Real Project: v1 → v4

This is an internal lesson built entirely from one real project's actual
numbers, mistakes, and fixes — fine-tuning Qwen3.8-27B on Apple MLX to
teach it to rewrite AI-generated text so it reads as human-written. Every
config, error message, and wrong turn below happened in this repo. Use it
to learn LoRA fine-tuning the way we actually learned it: by hitting real
walls, and figuring out which wall was load-bearing and which wasn't.

Companion reading: `CONTEXT.md` (dated technical log this is distilled
from), `EXPERIMENTS.md` (full project narrative), `results/*.json`
(structured before/after numbers for each version).

---

## The project, in one paragraph

Goal: given AI-generated text (ChatGPT/Claude/etc. output), rewrite it so
it reads as human-written — not detection-evasion, but recovering the
texture (structure, pacing, specificity) that makes writing feel authored
rather than generated. Approach: LoRA fine-tune Qwen3.8-27B on
`{input: ai-generated text, target: human-written text}` pairs, using
MLX (Apple's Metal-backed framework) because the training machine is an
M5 Max with 128GB unified memory, not a CUDA box. Four major versions,
each fixing a real problem the previous one exposed.

---

## v1: the wrong pairing, and a bug that only showed up on real test data

**Data prep.** Source: `data/raw.jsonl`, 2,069 pre-2022 C4 web-text
records (chosen pre-2022 to reduce the odds any of it was already
AI-generated itself). `neutralize.py` took each real human text and asked
an LLM (Claude, via `--backend anthropic`) to **flatten it to neutral,
generic phrasing** — producing `pairs.jsonl`: `{neutral: LLM-flattened
version, styled: original real human text}`. Split 90/10 into
`dataset/{train,val}.jsonl` (1,861 / 206), converted to MLX chat format
via `prep_finetune.py`.

**Training config** (`adapters/adapter_config.json`):
```
batch_size: 1, num_layers: 8, max_seq_length: 1024, grad_checkpoint: true
learning_rate: 1e-5 (never explicitly set — framework default)
lora rank: 8, scale: 20.0, optimizer: adam, mask_prompt: false
iters: 600, val_batches: 8, steps_per_eval: 50
```

**Result on paper:** looked great. Val loss 3.79→1.71 over 600 iters,
and a stylometric overlap check against 5 held-out human-reference texts
went from 5.4/9 (base model) to 6.6/9 (adapted) — a real, positive
improvement on the metric we were tracking.

**The bug this metric hid.** The `neutral → styled` pairing doesn't teach
"turn AI text into human text" — it teaches "turn *this specific LLM's
flattening transform* back into the original." Those are different
problems with different tells. Confirmed by testing **genuinely
out-of-distribution text** — a fresh paragraph never seen in training,
and a real ~4,270-character piece of the project owner's own LinkedIn
writing:

- Fresh paragraph: adapter output was a **byte-for-byte identical echo**
  of the input. Zero changes.
- Real LinkedIn piece: near-verbatim echo (4,271 vs. 4,270 characters,
  first 300+ characters identical).

**Lesson 1 — the metric you're optimizing can actively mislead you if
it's measured in-distribution only.** The adapter got *better* at a task
(un-flattening) that wasn't the task we actually wanted (rewriting
arbitrary AI text). A held-out validation set drawn from the same
pipeline as training data will validate "did the model learn the
training distribution," not "does the model do the job." You need a
probe that's genuinely foreign to the training process, not just a
held-out split of the same generation.

---

## v2: fixing the pairing, following published methodology

**The fix.** Two published AI-vs-human detection corpora — HART's
"Type-3" construction and MAGE's domain-matched generation — both build
their AI-text side the same way: extract a topic/subject from the human
text, then have an LLM write **fresh content from the topic alone, with
zero access to the original's phrasing or structure.** That's a
structurally different, and correct, construction: it produces text
whose only relationship to the human original is the topic, so a model
trained on these pairs has to learn genuine AI-flatness-to-human-texture
transfer, not reverse a known transform.

New pipeline (`aigenify.py` / `scratch_aigenify_full.py`): (1) extract a
topic/subject brief from the human text, (2) ask an LLM to write freely
on that topic. Output: `{topic, ai, human}` — deliberately different
field names from v1's `{neutral, styled}` so the two pipelines can never
be confused by accident.

**Anti-contamination rule, established here and held for the rest of the
project:** the AI-text generator must be a **different model family**
than the model being fine-tuned. Fine-tuning Qwen3.8 → generate the
AI-side with Gemma. If Gemma were ever fine-tuned on this same
methodology, Qwen3.8 would become its generator (role-swapped, never
self-generated). Rationale: a model fine-tuned to fix its own
generator's idiosyncratic tells learns a narrower, less general fix.

**Data prep.** `data/raw_filtered.jsonl` (2,068 candidates, records over
1,800 chars skipped to bound generation time) → 1,199 `{topic, ai,
human}` triples via `mlx-community/gemma-4-31b-it-4bit`, zero errors.
Split 1,079 train / 120 valid (seed 42). System prompt fixed for the
whole project from here on: *"Rewrite the following AI-generated text to
sound genuinely human-written, not AI-generated."*

**Training config** (`adapters_v2/adapter_config.json`) — **identical
settings to v1**, deliberately, to isolate the pairing-methodology change
as the only variable:
```
batch_size: 1, num_layers: 8, max_seq_length: 1024, grad_checkpoint: true
learning_rate: 1e-5, lora rank: 8, scale: 20.0, optimizer: adam
mask_prompt: false, iters: 600, val_batches: 25, steps_per_eval: 200
```

**Result.** Val loss 3.791 (iter 1) → 1.927 (iter 600), steep drop to
~1.8 by iter 400 then a plateau through 600 — same overall shape as v1,
slightly higher final numbers, consistent with this being a genuinely
harder, more heterogeneous task than reversing one fixed transform.
Held-out stylometric overlap: 4.6/9 — **lower** than v1's 6.6/9.

**Re-running the exact two OOD probes that broke v1:**
- Fresh paragraph: **0 identical leading characters.** Genuine rewrite,
  noticeably more casual register ("has really taken off," "not all
  smooth sailing").
- Real LinkedIn piece: **0 identical leading characters.** Sentence
  structure changed throughout, dialogue reformatted with proper
  quotation marks, some phrasing altered — a real paraphrase, not a copy.

**Lesson 2 — a worse proxy score and a passing real-behavior test beats a
better proxy score and a failing one.** 4.6/9 looks like a regression
next to 6.6/9 if you only read the number. It isn't. The in-distribution
metric and the actual goal had come apart in v1; v2 gave up proxy
performance to actually achieve the real goal. Always hold at least one
genuinely out-of-distribution test that you trust over whatever metric
you're nominally optimizing, and expect them to disagree sometimes.

---

## v3: does more context help? (mostly a negative/neutral result, useful anyway)

**What changed:** identical data (`mlx_data_v2`, same 1,079/120 split) and
identical settings to v2, except `max_seq_length: 1024 → 4096`
(`adapters_v3_ctx4096`). Single-variable test: does a wider training
window improve anything, given these training examples are often longer
than 1024 tokens?

**Result:** val loss 1.705 / train loss 1.759 at 600 iters — on the same
scale as v1 (this was still `mask_prompt: false`, unmasked whole-sequence
loss), and directionally similar to both prior runs. No crash at this
scale (this was on the smaller 1,199-record corpus, not yet the
full-corpus scale-up — the OOM issue below didn't appear until v4's much
larger run stressed memory differently). Not written up with its own OOD
echo-test in the same depth as v2, so treat this as a config data point,
not a fully validated separate release.

**Lesson 3 — change one variable, and be honest when a change doesn't
obviously help.** Not every experiment needs to produce a triumphant
finding. v3 exists in the project history specifically so that later
(in v4) we already knew "long context alone isn't an unambiguous win" —
which fed directly into deciding to keep `max_seq_length` conservative
once the Metal OOM bug forced the question anyway.

---

## v4: scaling 20x, and where the real engineering pain lived

**Data prep at scale.** Source corpus grew from ~2,000 to **7,933
articles**. New step: `chunk_corpus.py`, a paragraph-aligned chunker —
greedily packs whole paragraphs up to 4,096 characters, hard-splitting
only individual paragraphs that themselves exceed the limit (on
whitespace, never mid-word). This preserved ~99.93% of source content,
versus 37-83% lost with flat truncation. Output: **24,606 chunks.**

AI-side regeneration moved from local Gemma inference to **OpenRouter**
(cloud API, multi-provider pinned for throughput — same anti-
contamination rule held, just a different execution path), producing
**24,604 unique `{topic, ai, human}` records** (2 lost to real
provider/dedup noise across parallel generation processes). This is
where most of the session's non-training engineering time went: handling
provider rate-limiting, a real account credit-exhaustion event, and a
structural resume bug where one process kept reprocessing already-done
records because it never re-checked siblings' progress. None of that is
LoRA-specific, but it's the unglamorous majority of the work in scaling
any fine-tuning data pipeline — collecting and generating the data
reliably at 20x scale is a bigger lift than the training run itself.

### Bug A: confirmed upstream MLX/`qwen3_5` Metal OOM — not our config

Every attempt at `--max-seq-length` 2048/3072/4096 on the full-corpus run
crashed identically: `RuntimeError: [METAL] Command buffer execution
failed: Insufficient Memory`, always right after Iter 1 validation, on
the first real backward-pass gradient computation
(`mx.eval` in `mlx_lm/tuner/trainer.py`).

Diagnosed like an experiment, one variable at a time:

| Attempt | Changed | Result |
|---|---|---|
| 1 | seq-length 4096, num_layers 8 | crash |
| 2 | seq-length 3072 (only) | crash — ruled out 4096 specifically |
| 3 | seq-length 3072, num_layers 4 (halved) | crash — ruled out num_layers |
| 4 | seq-length 3072, outlier records >3072 tokens filtered | crash — ruled out "one huge record" |
| 5 | seq-length 2048, fresh ≤2048-token outlier filter | crash again — ruled out outlier-length theory entirely |
| 6 | **seq-length 1024** | **worked** |

WebSearch on the exact error signature turned up two independent,
matching upstream GitHub issues: `ml-explore/mlx-lm#1206` and
`ml-explore/mlx#3539` — a known bug where MLX's Metal backend doesn't
recycle KV-cache buffers between training steps for the `qwen3_5`
architecture specifically, so memory accumulates until it OOMs above a
hardware-dependent threshold. **`max_seq_length: 1024` on this stack, for
this architecture, is a wall, not a choice.**

**Lesson 4 — isolate one variable per attempt before concluding "it's a
bug" or "it's our data."** Each ruled-out theory (seq-length alone,
num-layers, outlier records) was tested independently. That's what made
"confirmed upstream bug, cite two GitHub issues" a trustworthy conclusion
instead of a guess dressed as certainty.

### Bug B: `mask_prompt=true` + truncation = silent `NaN`, not an error

Once stable at 1024, a full parameter audit (prompted by asking "are we
actually using good settings, or just the ones that didn't crash?")
found real problems beyond the OOM workaround:

- `learning_rate: 1e-5` (still the untouched framework default across
  v1-v4 until this point) produced loss that oscillated noisily in a
  1.85-2.2 band from iteration ~60 onward with no further descent — at
  `batch_size: 1` with zero gradient accumulation, every reported loss
  is a single example's loss, not an average, so this reads as "too
  little signal per step to see past the noise," not necessarily a true
  plateau.
- `rank: 8` (unchanged since v1) is plausibly too narrow for a broad
  stylistic-transfer task, versus a narrow correction.
- `optimizer: adam` (unchanged since v1) lacks weight decay; `adamw` is
  the more standard choice.
- `mask_prompt: false` (unchanged since v1) meant loss was computed over
  the *entire* sequence — including the system+user turns the model is
  just reading as context, not generating. That dilutes the learning
  signal with "predict text you were just given."

Fixing `mask_prompt` to `true` is conceptually correct — but masking
happens **after** truncation. If a record's system+user portion alone is
already ≥1024 tokens, truncating to that length leaves **zero** assistant
(target) tokens in the visible window. The loss computation becomes an
average over zero valid tokens — a `0/0`, which doesn't raise an error in
floating point, it silently becomes `NaN`. One `NaN` in a batch poisons
the entire subsequent weight update permanently.

Measured directly: **807 of 21,371 training records (3.8%)** and 91 of
2,374 validation records had prompt-alone length ≥1024 tokens. Training
shuffles batches, so it ran clean for ~30 iterations before drawing one
of the 807 "landmine" records and going NaN at iteration 40 — reproduced
twice, identically, before the cause was found.

**A tooling trap inside this same bug hunt:** the first attempt to
measure these lengths used `transformers.AutoTokenizer.from_pretrained`
on the MLX-converted model directory. It loaded without error but
returned nonsense (`full_len=2` for a multi-paragraph article) because it
silently failed to apply the real chat template against this checkpoint
layout. Switching to the framework's own loader
(`mlx_lm.tokenizer_utils.load(Path(model_dir))`) gave correct numbers
immediately.

**Fix:** filter out any record whose prompt-alone tokenized length (a
different, easy-to-conflate quantity from *full example* length — the
filter already applied to bound full length at ≤2048 tokens did **not**
catch these) is ≥1024, computed with the correct tokenizer, before
training — not discovered by watching it crash.

**Lesson 5 — "it imported and ran without an exception" is not the same
as "it did the right thing."** A library silently returning degenerate
output is often worse than one that errors loudly, because it looks like
evidence. Sanity-check suspiciously small or round numbers before trusting
them.

**Lesson 6 — changing what a metric is computed over silently breaks
comparability.** Turning on `mask_prompt` dropped reported Iter-1
validation loss from ~3.49 (v1/v2/v3's unmasked, whole-sequence measure)
to ~2.2 (masked, assistant-tokens-only) — **before a single training step
ran.** That's a measurement-scale change, not a capability improvement.
Any v4 loss number must be flagged as not directly comparable to v1/v2/v3
without saying so explicitly.

### Learning rate: real experiments, not a lookup table

Three values tried in sequence on the corrected (masked, rank-16,
adamw, grad-accumulation-4) config, each with a falsifiable signal:

1. **`1e-5`** (original default): stable, flat-noisy from iter ~60 on.
2. **`5e-5`** (general LoRA literature suggests ~2e-4; chose conservative
   middle ground for a subtle style-transfer task, not new-capability
   teaching): survived past the NaN fix (confirming that fix), but loss
   **rose** through iterations 10-30 (2.42→2.45→2.51) then oscillated
   2.1-2.6 through iteration 100 with no rolling-average improvement over
   the starting point — a genuine instability signature (optimizer
   overshoot), not just noise, since grad accumulation should have
   smoothed single-example variance.
3. **`2e-5`**: launched after killing the 5e-5 run; behavior as of this
   writing still being evaluated over a longer window before drawing a
   conclusion.

**Lesson 7 — don't call a noisy curve a plateau, and don't call a curve
"unstable" from 30 iterations either.** Both mistakes are available at
`batch_size 1`; distinguishing real signal from sampling noise took
watching ~100 iterations of rolling average each time, not 20-30.

---

## Quick-reference checklist for the next fine-tune

- [ ] Before trusting an in-distribution metric, build at least one
      genuinely out-of-distribution probe and check the model doesn't
      just echo/paraphrase-trivially — the actual failure mode v1 had.
- [ ] If generating synthetic training data with an LLM, use a different
      model family than the one you're fine-tuning, and make sure the
      construction gives the generator zero access to the target's
      phrasing (topic-only), not a flattened version of it.
- [ ] Change one variable at a time when diagnosing a crash or an
      unexpected metric change — combining a settings change with a data
      change in the same attempt destroys your ability to attribute
      cause.
- [ ] If a crash is reproducible and setting-sensitive, search the exact
      error signature before assuming it's your config — it may be a
      known upstream bug (cite the issue, don't just work around it
      silently).
- [ ] At `batch_size 1` with no gradient accumulation, don't call a noisy
      loss curve a "plateau" without ~100 iterations of rolling-average
      evidence — you can't distinguish signal from single-example noise
      on a shorter window.
- [ ] If masking prompt tokens from loss, explicitly check for records
      whose prompt-alone length already exceeds your truncation limit —
      filter those out before training; don't wait to see a silent NaN.
- [ ] Verify tokenizer/library output isn't silently degenerate — a
      suspiciously small or round number is a bug in your checking code,
      not a real result.
- [ ] Any time a metric's measurement basis changes (masking on/off, a
      different eval set, a different tokenizer), explicitly flag that
      old and new numbers are not comparable — don't let them sit side by
      side in a report without that caveat.
- [ ] Keep a genuine out-of-distribution test separate from whatever
      proxy metric you're optimizing against, and trust it over the proxy
      when they disagree.
