# Experiments Log — Human-Like AI Writing Fine-Tune

Running record of this project: what it is, why each step happened, what
was tried, and before/after samples. Meant as raw material for a longer
write-up, not a polished doc — add to it as the work progresses.

## What this project is

A LoRA fine-tune that teaches an LLM to write in a "human" voice instead
of typical flattened AI-neutral prose. The core idea: take real human
text, use an LLM to strip its voice down to neutral/generic phrasing,
then train a model on the *reverse* mapping — neutral input in, real
human-voiced output out. The target is style transfer (neutral → human),
not synthetic "human-sounding" text generation from scratch.

## Why

Off-the-shelf LLM output has a recognizable flatness — hedging,
overuse of certain constructions (em dashes, "furthermore," parallel
tricolons), uniform sentence rhythm. The hypothesis: if you fine-tune on
pairs where the *target* side is always genuine human writing, and the
*input* side is the AI-neutralized version of that same text, the model
learns to reintroduce the specific stylistic signal it's currently
missing, rather than learning a generic "sound human" instruction that
has no ground truth to anchor to.

## Pipeline stages (see `pipelines/human-like-writing/README.md` for full CLI)

1. `fetch-corpus` — pull pre-2022 C4 web text as the human reference sample.
2. `filter-domains` — narrow to blog/newsletter-style domains.
3. `neutralize` — LLM (Claude/OpenAI/Gemini) flattens each human sample to
   neutral phrasing. **Critical detail:** the neutral side is LLM-written;
   the styled/target side is the original real human text, unmodified.
4. `build-dataset` — split neutral/styled pairs into train/val.
5. `prep-finetune` — convert to chat-format JSONL
   (`{"messages": [system, user, assistant]}`) for `mlx-lm`.
6. `evaluate` — stylometric scoring of generated output against the human
   reference distribution (sentence length, type-token ratio, function-word
   rate, punctuation rates including em-dash rate).

## Dataset snapshot (as committed 2026-09-21)

| file | records | role |
|---|---|---|
| `data/raw.jsonl` | 2,069 | raw C4 human text sample |
| `data/raw_filtered.jsonl` | 2,068 | minus 1 dropped record |
| `data/raw.blogs.jsonl` | 61 | narrowed to blog/newsletter domains |
| `data/pairs.jsonl` | 2,067 | neutral/styled pairs |
| `data/dataset/train.jsonl` | 1,861 | pairs.jsonl train split |
| `data/dataset/val.jsonl` | 206 | pairs.jsonl val split |
| `data/finetune_train.jsonl` | 1,861 | chat-format, ready for mlx-lm |
| `data/finetune_val.jsonl` | 206 | chat-format, ready for mlx-lm |

### Sample pair (`data/pairs.jsonl`, id `c4-0`)

**neutral (LLM-flattened, model input):**
> A beginner BBQ class will take place in Missoula.
>
> The class will help participants improve their BBQ skills. It will take
> place on Thursday, September 22nd. World Class BBQ Champion Tony Balay
> from Lonestar Smoke Rangers will teach the class. The class is for
> people who want to improve their culinary skills.
>
> The class will cover the information needed to compete in a KCBS BBQ
> competition. Topics will include techniques, recipes, timelines, meat
> selection and trimming, and smoker and fire information.
>
> The class costs $35 per person. Spectators can attend for free. The
> class fee includes either a t-shirt or an apron. Participants will also
> taste samples of each prepared meat.

**styled (real human text, training target):**
> Beginners BBQ Class Taking Place in Missoula!
> Do you want to get better at making delicious BBQ? You will have the
> opportunity, put this on your calendar now. Thursday, September 22nd
> join World Class BBQ Champion, Tony Balay from Lonestar Smoke Rangers.
> He will be teaching a beginner level class for everyone who wants to
> get better with their culinary skills.
> He will teach you everything you need to know to compete in a KCBS BBQ
> competition, including techniques, recipes, timelines, meat selection
> and trimming, plus smoker and fire information.
> The cost to be in the class is $35 per person, and for spectators it is
> free. Included in the cost will be either a t-shirt or apron and you
> will be tasting samples of each meat that is prepared.

This pair illustrates the signal the model is meant to learn: direct
address ("Do you want to..."), exclamation, informal connective tissue
("He will teach you everything..."), versus the neutral version's flat
declarative sentences.

## Model

**`Qwen3.8-27B`** — vision-language model (`image-text-to-text`,
`qwen3_5` architecture), text tower used here for a text-only fine-tune.
Base repo: `Qwen/Qwen3.8-27B`. Pre-converted 4-bit MLX checkpoint used
directly instead of converting from scratch: `mlx-community/Qwen3.8-27B-4bit`.

Both repo IDs were independently verified via direct `curl` against the
Hugging Face API from the training machine on 2026-09-21 (see
`CONTEXT.md` for why this verification step mattered — an initial
WebFetch-based check returned suspiciously polished/templated metadata
that wasn't trusted at face value, so it was re-confirmed via raw HTTP
status codes and JSON payload).

## Hardware / environment

- Target machine: Apple Silicon, 128GB unified memory (macOS 26.7).
- Framework: `mlx-lm` (Apple Metal-backed MLX), not a CUDA stack.
- venv: `pipelines/human-like-writing/mlx-env`.

## The story, before → after

A narrative pass over the log below, for anyone who wants the arc rather
than the timestamps.

**The premise.** AI writing has a flatness you can feel before you can
name it — the hedging, the parallel tricolons, the uniform sentence
rhythm. A 2025 paper ("Catch Me If You Can? Not Yet") tested the obvious
fix — show the model a few examples of someone's real writing and ask it
to imitate the voice — and found it doesn't hold up under rigorous
stylometric analysis. So this project didn't try to prompt its way past
the flatness. It tried to train past it: take real human writing, ask an
LLM to flatten it into neutral, boring phrasing, then fine-tune a model
on the reverse — neutral in, the *original human sentence* out. The bet
was that a model taught the transformation directly would generalize
better than one merely shown examples.

**Getting the pieces in place.** The dataset already existed —
2,067 neutral/styled pairs built from pre-2022 web text, split into
1,861 train / 206 validation. The model, `Qwen3.8-27B`, needed
independent verification before trusting it: an early automated check
came back with suspiciously polished, almost too-complete metadata, so
it got re-verified by hand with a direct `curl` against the Hugging Face
API rather than trusted at face value. It was real. So was the
pre-converted 4-bit MLX build, which downloaded clean at 15GB after one
false start — the deprecated `huggingface-cli` silently did nothing on
the first attempt, printing a warning and exiting 0 with no files
written. That "exit code 0" would keep coming back to bite over the
course of this project; verifying actual files on disk, every time,
became the standing rule rather than the exception.

**Training, and the wall it hit twice.** The first real LoRA run OOM'd
on iteration one — this machine runs with zero swap configured, so a
memory spike doesn't degrade, it just dies. Adding gradient checkpointing
fixed it. Pushing the sequence length up to capture more of the ~30% of
training pairs that were getting truncated seemed like the obvious next
improvement — and OOM'd again, even with checkpointing on. So the run
went out at the safer, already-proven setting, accepting that some long
examples would lose their tail end. 600 iterations, about 35 minutes,
peak memory a flat, boring 58GB the entire way. The loss curve told its
own story: a steep drop from 4.6 to under 2.0 in the first 50-100
iterations, then 500 more iterations of essentially treading water in a
noisy plateau between 1.55 and 2.1. Most of what the adapter was ever
going to learn, it learned in the first sixth of the run.

**The bug that made the first result look like a null result.** Every
single one of the first 10 generated samples — base model and fine-tuned
model alike — came back as pure internal monologue: "We need to answer
user's request... but no target author specified... maybe..." Never an
actual rewrite. It looked, for a moment, like the whole approach had
failed to produce usable output at all. It hadn't — the model's chat
template defaults to a "thinking" mode that, given an ambiguous system
prompt (the neutral→human instruction has no explicit target style
stated, because in training the *pairs* teach that implicitly), let the
model reason forever without ever committing to an answer. One flag,
`enable_thinking=False`, and it started writing real sentences
immediately.

**The actual result.** With the bug fixed, the two sides could finally
be compared honestly. On the five held-out validation prompts, scored
against their matching real human reference text on nine stylometric
features (sentence length, word length, lexical diversity, function-word
rate, punctuation habits): the base model averaged 5.4/9 features
overlapping the human range; the fine-tuned model averaged 6.6/9. Every
sample improved or held steady. Nothing got worse. On one sample, "We
hurl bowling balls at wickets scrawled on the brick" (base) became "We
hurl bowling balls at wickets painted on the wall" (fine-tuned) — closer,
almost word-for-word in places, to the actual human line underneath it.
That is a real, measured, small-sample signal that the neutral→human
pairing approach moved the model's output closer to how a human actually
wrote, not just closer to *sounding* human in some generic sense.

**Then the honest complication.** Held-out validation samples come from
the same corpus the model trained on — a fair test of interpolation, not
of generalization. So it got tried on a topic written from scratch,
about remote work, nothing like anything in the training data. The base
model produced a fluent, over-written piece full of exactly the kind of
AI tells this whole project set out to remove ("the cubicle was a
relic," "a digital ghost of connection"). The fine-tuned model did
something worse than write badly: it didn't write at all. It echoed the
neutral input back verbatim, unchanged, word for word. Whatever the
600-iteration LoRA adapter learned, on this small dataset, doesn't yet
generalize past the distribution it was trained on — it may have picked
up something closer to a narrow, corpus-specific pattern than a portable
"add human voice" skill.

That's where this stood after the first run: a real, positive, measured
result on in-distribution data, and a real, unresolved generalization
gap on anything outside it.

**Realizing the experiment was aimed at the wrong target.** The
generalization gap turned out not to be a data-quantity problem — it was
a design problem. The whole point of this project was converting
*genuinely AI-generated text* into human-sounding text. But the training
pairs were (LLM-flattened human text) → (original human text): the model
was being taught to reverse one specific, narrow, mechanical flattening
transform, not to recognize and fix the actual tells of AI-generated
prose. Flattened text and genuinely-AI-generated text turned out to be
different distributions with different tells, and a model trained to
undo one doesn't automatically know how to undo the other. That's
exactly what the verbatim-echo result was showing: outside the
flattening distribution, the adapter had nothing to grab onto, so it
grabbed nothing and passed the input straight through. Two more tests
made this concrete rather than theoretical — a fresh, out-of-distribution
paragraph on remote work came back **byte-for-byte identical** to the
input, and the same thing happened on a piece of the author's own real
writing (a genuine LinkedIn post, "Build backwards from the pain"): the
adapted model's "rewrite" was 4271 characters against the original's
4270, near-verbatim from the first line.

**Redesigning the pairing, validated against real published methodology.**
The fix: pair (genuinely AI-generated text) → (original human text)
directly, generated the way two published AI-vs-human detection corpora
do it — HART's "Type-3" construction and MAGE's domain-matched
generation — both of which write fresh AI content from a topic/subject
extracted from the human text, with *no access* to the original's
phrasing or structure, specifically to avoid the paraphrase-compression
trap this project had just fallen into. A second design decision followed
from the first: generating the "AI text" side with the *same* model being
fine-tuned (Qwen3.8) risked teaching the adapter to fix only Qwen's own
idiosyncratic tells rather than general AI-flatness — so Gemma-4-31B, a
different model already downloaded locally, was used as the generator
instead. A 15-sample test batch confirmed the new pipeline produced real,
independent AI writing (not echoes, not paraphrases) before committing to
the full run.

**The corrected build.** 1,199 (topic, AI-text, human-text) triples were
generated via Gemma across roughly 3.25 hours, zero errors. Split
1,079/120 train/valid, reformatted into chat-format training pairs with
the system prompt *"Rewrite the following AI-generated text to sound
genuinely human-written, not AI-generated."* A fresh LoRA adapter
(`adapters_v2`) was trained from the same base model with the same
validated settings as the first run (grad-checkpoint, max-seq-length
1024, 8 layers, 600 iterations) — no OOM, peak memory 46.9GB, val loss
dropped from 3.79 at iteration 1 to a 1.7–1.9 plateau by iteration 400,
essentially the same shape as the first run's curve.

**The result: the echo bug is fixed.** Re-running the exact same two
out-of-distribution tests that broke the first adapter: the remote-work
paragraph — which the v1 adapter echoed with zero changes — now comes
back as a genuinely rewritten paragraph, same facts, different sentences,
noticeably more casual voice ("has really taken off," "not all smooth
sailing"). The real "Build backwards from the pain" piece, which v1
echoed near-verbatim, now comes back as a substantive paraphrase
throughout — restructured sentences, reformatted dialogue, some
reworded details — 4,156 characters against the original's 4,270, with
zero identical leading characters. On the held-out validation set (a
different, harder eval than the first run's, since genuine AI-text
rewriting is a more heterogeneous task than reversing a fixed
flattening transform), the stylometric overlap averaged 4.6/9 — lower
than the first run's in-distribution 6.6/9, but that's not a fair
apples-to-apples comparison, and it's a smaller price than what it
bought: a model that actually rewrites instead of one that only ever
learned to undo its own training-time preprocessing.

Full results: `pipelines/human-like-writing/results/qwen27b_v2.json`
(training config, loss curve, stylometric scores, and both OOD
before/after excerpts in full).

## History log

### 2026-09-21 — Model download + smoke test

- Downloaded `mlx-community/Qwen3.8-27B-4bit` to
  `pipelines/human-like-writing/qwen27b-mlx/` (15GB, 3 safetensors shards).
- **First download attempt failed silently**: used deprecated
  `huggingface-cli download`, which printed a deprecation notice and
  exited 0 without downloading anything. Caught this by verifying actual
  files on disk (`du -sh`, `ls`) rather than trusting the "completed,
  exit code 0" task status alone. Re-ran with the current `hf download`
  command, which worked.
- Verified all 3 safetensors shards match `model.safetensors.index.json`
  exactly (no missing/corrupt shards).
- Loaded model via `mlx_lm.load()` — succeeded, tokenizer vocab size
  248,044.
- Ran a generation smoke test:
  ```
  mlx_lm.generate --model ./qwen27b-mlx \
    --prompt "Write one sentence about the weather." --max-tokens 60
  ```
  Output included visible chain-of-thought reasoning (model has a
  reasoning/thinking mode) followed by a clean final answer: *"The
  weather is sunny and warm today."*
  - **Prompt processing:** ~36 tokens/sec
  - **Generation:** ~34.3 tokens/sec
  - **Peak memory:** 15.5 GB (well within 128GB budget, plenty of
    headroom left for LoRA optimizer state + activations)

### 2026-09-21 — Qwen3.8-27B: LoRA training run + results

**Training.** Ran `mlx_lm.lora` full 600-iteration LoRA fine-tune.
First attempt at `--max-seq-length 1024` (no `--grad-checkpoint`) OOM'd on
iteration 1 with a Metal `Insufficient Memory` error — this machine has
zero swap configured, so a memory spike hard-fails rather than degrading.
Added `--grad-checkpoint`, which fixed it. Also tried raising to
`--max-seq-length 2048` (since ~30% of the 1,861 training pairs exceed
1024 tokens and get truncated) — that OOM'd too even with grad
checkpointing, so training used the validated `1024` setting, accepting
partial truncation on the long tail (median example length is 671
tokens, so most examples are unaffected).

Final settings: `--batch-size 1 --num-layers 8 --max-seq-length 1024
--grad-checkpoint`, default learning rate (1e-5).

- **Final loss:** val 1.705, train 1.759 (iter 600).
- **Loss shape:** steep drop from 4.626 (iter 1) to ~1.9 by iter 50-100,
  then a plateau oscillating between ~1.55 and ~2.10 for the remaining
  500 iterations with no further sustained improvement — most real
  learning happened in the first ~150-200 iterations. Charted in
  `pipelines/human-like-writing/loss_chart.png` (line) and
  `loss_chart_bar.png` (checkpoint bars).
- **Peak memory:** 58.16 GB throughout, stable, well under the 128GB
  budget.
- **Runtime:** ~35 minutes for 600 iterations (~0.10-0.25 it/sec,
  variable with per-batch sequence length).

**Bug found and fixed: thinking-mode generation trap.** Both the base
model and the LoRA-adapted model, when generating on the 5 held-out val
prompts with `--max-tokens 600`, produced *only* internal
reasoning/thinking-mode text for every single sample — the model never
completed its chain-of-thought long enough to emit an actual rewrite, so
all 10 initial samples were unusable garbage (e.g. "We need to answer
user's request... But no target author specified... Maybe..."). Root
cause: Qwen3.8's chat template defaults to `enable_thinking=true`. Fixed
by passing `enable_thinking=False` to `apply_chat_template()` for all
inference calls. Confirmed via one manual test producing a real,
coherent rewrite immediately after the fix. Re-ran both baseline and
adapted generation correctly afterward.

**Held-out generation + stylometric eval.** Generated on the same 5
held-out `data/dataset/val.jsonl` prompts (ids: `c4-836`, `c4-1419`,
`c4-902`, `c4-854`, `c4-757`) for both the base model and the LoRA
adapter, then scored both against the 5 matching human reference texts
using `human_like_writing.evaluate` (`--truncate-words 100`, em-dash
rate excluded as non-informative — near-zero variance in this small
reference sample).

| | Base model (before) | LoRA-adapted (after) |
|---|---|---|
| Per-sample overlap (out of 9 features) | 4, 6, 8, 3, 6 | 6, 6, 9, 5, 7 |
| **Average overlap** | **5.4 / 9** | **6.6 / 9** |

Every sample improved or held steady — none regressed. This is a small
sample (n=5) but a real, measured, directional signal that the
neutral→human paired fine-tune moved generated text closer to the human
reference distribution than the base model alone.

**Before/after/human excerpt** (id `c4-836`):

- *Human:* "Bowling balls at painted on wall wickets. / Kicking bottles
  through posts in the backstreet. / Clutching all of our football
  tickets." (verse-like, fragmented)
- *Base (before):* "We hurl bowling balls at wickets scrawled on the
  brick; we kick bottles through the posts in the backstreets. We clutch
  football tickets like talismans..." (fluent but generic literary
  paraphrase)
- *Adapted (after):* "We hurl bowling balls at wickets painted on the
  wall, kick bottles through posts in the backstreet, and clutch
  football tickets like talismans..." — closer lexical/phrase match to
  the human original ("painted on the wall", "posts in the backstreet")
  than the base model's paraphrase.

Full data: `pipelines/human-like-writing/results/qwen27b.json` (all 5
samples, full text, per-sample overlap scores, training config).

### 2026-09-22 — Corrected pairing (AI-text → human-text): corpus, retrain, verdict

**Why this run exists.** The 2026-09-21 run above showed a real
in-distribution stylometric improvement (5.4/9 → 6.6/9) but a critical
generalization failure: on fresh, out-of-distribution text, the adapter
echoed its input back near-verbatim instead of rewriting it. Root cause,
confirmed by inspection: the training pairs were (LLM-flattened human
text) → (original human text), which teaches "undo one specific
flattening transform," not "recognize and fix genuine AI writing." This
project's actual goal was always the latter — converting genuinely
AI-generated text into human-sounding text.

**Corpus.** Rebuilt via the HART Type-3 / MAGE-style methodology:
`scratch_aigenify_full.py` extracted a topic/subject brief from each of
1,199 human-text records (of 2,068 candidates in `raw_filtered.jsonl`,
records over 1,800 chars skipped to bound total runtime), then asked
Gemma-4-31B — deliberately a *different* model from the one being
fine-tuned, to avoid the adapter only learning to fix Qwen's own
idiosyncrasies — to write fresh AI content on that topic alone, with no
access to the original phrasing. 1,199/1,199 succeeded, 0 errors, ~3.25
hours total. Output: `data/corrected_pairs_qwen_corpus.jsonl` (fields:
`id`, `human`, `ai`, `topic`). Split 1,079 train / 120 valid (seed 42),
converted to chat format with system prompt *"Rewrite the following
AI-generated text to sound genuinely human-written, not AI-generated."*
— saved to `data/corrected_dataset_qwen/{train,valid}.jsonl` (with ids,
for traceability) and `mlx_data_v2/{train,valid}.jsonl` (flat, for
`mlx_lm.lora`). Original `data/dataset/` and `mlx_data/` left untouched.

**Retrain.** Same validated settings as the original run
(`--grad-checkpoint --max-seq-length 1024 --num-layers 8 --batch-size 1
--iters 600`), fresh adapter path `adapters_v2/` so the original
(now-superseded) `adapters/` stays intact for comparison. No OOM. Val
loss: 3.791 (iter 1) → 1.927 (iter 600), plateauing around 1.7–1.9 from
iter ~400 on — same shape as the first run, slightly higher floor,
consistent with this being a harder, more heterogeneous task. Peak
memory 46.9GB. Adapter saved, 29.2MB (`adapters_v2/adapters.safetensors`).
Full log: `training_v2_run.log`.

**Held-out stylometric eval.** 5 validation records, `adapters_v2`
output vs. the human reference: overlap 6, 4, 4, 4, 5 out of 9 —
average **4.6/9**. Lower than the first run's 6.6/9, but not a fair
apples-to-apples comparison (different held-out set, and rewriting
genuine AI prose is a more diverse task than reversing one fixed
mechanical transform).

**The critical test: does it still echo?** Reran the exact two
out-of-distribution probes that broke the original adapter:

- *Fresh remote-work paragraph* (the one `adapters/` echoed
  byte-for-byte, zero changes, last time): `adapters_v2` now produces a
  genuine rewrite — same facts, different sentences, a noticeably more
  casual register ("has really taken off," "not all smooth sailing,"
  "We've all had those awkward video calls"). Zero identical leading
  characters vs. the input.
- *The author's real LinkedIn piece* ("Build backwards from the pain,"
  4,270 chars — echoed at 4,271 chars, near-verbatim, by the original
  adapter): `adapters_v2` now produces a substantive paraphrase
  throughout the whole piece — restructured sentences, reformatted
  dialogue with proper quotation marks, some reworded details ("end
  units" → "vending units") — 4,156 chars, 0 identical leading
  characters. (Output hit the 900-token generation cap mid-final-sentence;
  a length-limit artifact, not an echo artifact.)

**Verdict: fixed.** The corrected (AI-text → human-text) pairing,
built with a cross-model, topic-matched, no-phrasing-leakage
methodology, resolves the verbatim-echo failure that the original
neutral→human pairing produced. The held-out stylometric score is lower
than the first run's, which is a real, honest tradeoff — but the thing
this whole redesign was for (does it generalize past its own training
distribution, on the actual target the project was built for) now
works. Full data, including both full OOD before/after texts:
`pipelines/human-like-writing/results/qwen27b_v2.json`,
`results/held_out_v2_samples.json`, `results/ood_echo_test_v2.json`.

### Next steps

- The held-out overlap score (4.6/9) leaves room to improve — larger
  corpus, more diverse topics, or more training iterations are the
  likely levers, in that order.
- Watch em-dash rate specifically once a larger held-out sample is used
  (flagged in `CONTEXT.md` as a strong out-of-distribution signal: even
  1-3 em dashes in a ~700-word sample pushed `em_dash_rate` to +1.6–1.9
  z-score outside the human range) — excluded from both n=5 evals so far
  since reference variance was too close to zero to be informative.
- Gemma 4 31B and Qwen3-Omni-30B-A3B training on the corrected pairing
  methodology (with Qwen3.8 as the cross-model AI-text generator, per
  the anti-contamination rule established above) were explicitly
  descoped from this phase of the project to focus on getting one model
  right first. Both models remain downloaded and available if that
  becomes the next priority.

## 2026-10-02 — v8 local 4,096-token LoRA training

### Problem

Previous local Qwen3.5 LoRA runs were limited to 1,024 tokens. Attempts at
2,048 tokens and above failed during the Metal backward pass. The 1,024-token
workaround let training run, but it truncated many long examples; v5 consequently
learned incomplete endings and produced loops. The full history is in
`CONTEXT.md`.

### Change

Added an opt-in, process-local checkpointing wrapper under
`pipelines/human-like-writing/experiments/mlx_checkpointing/`. It splits the
Qwen Gated DeltaNet recurrence into 32-token checkpointed sections. MLX
recomputes each section during backward propagation instead of retaining every
intermediate activation. The recurrent state remains differentiable across
section boundaries. Installed MLX packages and existing adapters were not
modified.

### Verification

- 32 numerical comparisons of outputs, recurrent state, and gradients against
  the original implementation passed across float32/bfloat16, masks, scalar and
  vector gates, grouped heads, and partial checkpoint sections.
- A synthetic full-model probe completed three 2,048-token steps at 41.22 GiB
  peak and three 4,096-token steps at 68.03 GiB peak, all with finite gradients.
- The standard compiled MLX trainer completed a 10-step real-data smoke run at a
  4,096-token ceiling. Peak reported memory was 65.591 GB. It saved checkpoints
  at steps 5 and 10; all 124 adapter tensors were finite and changed between
  checkpoints. The final adapter exactly matched checkpoint 10.
- An 8-micro-batch accumulation-4 check on the corrected dataset completed two
  optimizer updates, saved checkpoints at micro-batches 4 and 8, and left all
  124 tensors finite. Its small sampled validation moved from 2.143 to 1.653.
  This was an execution check, not a reliable quality measurement.

### Data correction

The previous v7 pair-level split leaked validation content: 2,578 of 2,938
validation targets were identical to a training target, and 2,918 validation
rows came from an article also represented in training. The replacement dataset,
`mlx_data_v8_factonly/`, uses only v7's fact-preserving flatten pairs.
Its source transformation asks a separate model to turn each human target into
generic AI prose while retaining every fact, name, number, date, and claim.

The new split assigns whole source articles to train or validation and removes
text overlap and duplicate targets. It contains 13,225 training examples from
3,965 articles and 1,634 validation examples from 458 separate articles. All
chats fit within 4,096 tokens and retain a nonempty supervised answer. This
checks structure and split integrity; a semantic audit is still needed to
measure whether the generation step preserved every claim.

### Current run

The 2,000-micro-batch local pilot was launched with a 4,096-token ceiling,
batch size 1, gradient accumulation 4, LoRA rank 16/scale 32 on the final eight
layers, AdamW, and a warmup plus cosine schedule from 1e-6 to a 2e-5 peak then
2e-6. It was deliberately stopped at micro-batch 20 before its first checkpoint:
a 500-update, 15%-of-data pilot still could not establish final model quality,
yet would consume substantial local time. Initial full validation was 1.870;
step-20 loss was 1.838 and peak memory 38.468 GB. No pilot adapter was retained.

Do not select a checkpoint by loss alone. Compare candidates against the base
model and v6@750 on a fixed unseen suite for factual retention, additions and
omissions, naturalness, loops, and complete endings. Resume details and the
live log location are in `experiments/mlx_checkpointing/HANDOFF.md`.

### Full v8 run — launch record

The experiment is now called **v8**. A complete local one-epoch run began on
2026-10-01 at 23:42 Pacific using
`lora_config_v8_full_epoch_4096.yaml`: 13,224 micro-batches, accumulation 4,
and therefore 3,306 optimizer updates. It uses the corrected fact-preserving,
article-disjoint 4,096-token dataset and the opt-in recurrent checkpointing
wrapper. The initial fixed trainer validation was **1.870** across 64 batches
and completed in 117.915 seconds. This launch record preceded the completed-run record below. Its log is
`training_v8_full_epoch_eager.log`; the failed compiled-launch log remains
separate. Quality is assessed with `evaluate_v8.py` on a fixed 24-item unseen
set against the base reference.

### v8 full local epoch — completed 2026-10-03

The complete v8 local run finished successfully after the long-context MLX
execution fix. It trained 13,224 micro-batches, representing one pass through
13,224 of the 13,225 article-disjoint, fact-preserving training examples, with
accumulation 4 (3,306 optimizer updates). It exited with code 0 and saved the
final 56 MB LoRA adapter plus eight numbered checkpoints. All 124 tensors in
each checkpoint and the final adapter were finite.

The first launch exposed an MLX compiler limitation: `mx.compile` recursively
walked the large 4,096-token graph created by recurrent checkpointing and did
not complete the first training batch. The process-local eager trainer in
`experiments/mlx_checkpointing/eager_trainer.py` removed that compilation step
without changing the model, data, objective, optimizer, or schedule. A gate on
the four longest v8 rows completed an accumulated optimizer update, saved an
adapter, and stayed below 66.929 GB. The full repaired run then completed at a
64.318 GB peak and roughly 63 tokens/second.

Trainer validation moved from 1.870 initially to 1.707 at checkpoint 1,652,
then 1.719, 1.757, 1.724, 1.724, 1.725, 1.678, and 1.728 at the final
validation. Thus the first checkpoint is the best candidate by trainer loss;
continuing the required full epoch was useful for mapping the later
trajectory, but lower later training learning rates did not beat that early
validation point.

#### Fixed unseen-suite evaluation — in progress

The evaluation suite is a fixed 24-item sample from the article-disjoint v8
validation split. It uses the v8 fact-preservation prompt and reports marker
retention, complete endings, repetition, footer artifacts, length, and input
copy diagnostics. It is a screening tool, not a substitute for human review of
factual additions, omissions, and naturalness.

The first two candidates have completed:

| Candidate | Mean marker recall | Complete | Repeated tails | High-copy outputs | Length ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.962 | 23/24 | 0 | 6 | 0.964 |
| v8 step 1,652 | 0.983 | 23/24 | 0 | 12 | 0.965 |
| v8 step 3,304 | 0.988 | 23/24 | 0 | 12 | 0.970 |

Both early v8 candidates preserve more named/numeric markers than the base
model. Both also trip the input-copy threshold more often, so factual retention
has improved but the selected adapter must still pass paired human review for
actual rewriting. Outputs live in `pipelines/human-like-writing/results/` as
`v8_0001652_v8_eval.json` and `v8_0003304_v8_eval.json`; the remaining
checkpoints and final adapter are being evaluated sequentially using
`evaluate_v8_checkpoints.py`.
