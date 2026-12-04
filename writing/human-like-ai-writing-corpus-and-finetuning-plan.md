# Human-Like AI Writing: Corpus and Fine-Tuning Plan

*Sep 19, 2026 · [@Sid](https://github.com/siddsdixit)*

> The build plan below is implemented as a runnable pipeline in
> [`pipelines/human-like-writing/`](../pipelines/human-like-writing/) —
> fetch, neutralize, pair, prep-finetune, and evaluate stages, each mapped
> to a numbered step here.

## Why prompting alone doesn't work

A 2025 research paper, ["Catch Me If You Can? Not Yet"](https://arxiv.org/abs/2509.14543), tested whether LLMs can imitate an individual author's implicit writing style using few-shot prompting — feeding the model a handful of the author's own samples. It used forensic linguistics techniques including authorship attribution, authorship verification, and stylometric distance analysis to check the results rigorously. The finding: LLMs still struggle to imitate the implicit writing styles of everyday authors. Few-shot prompting is a known weak point across the field, not a failure specific to any one approach.

Separately, AI-generated text carries detectable linguistic fingerprints regardless of topic: consistent overuse of specific words and phrases, formulaic and repetitive sentence structure, and a tendency toward emotional hedging and cognitive-sounding phrasing that reads as smooth but generic. "Humanizer" tools that add noise or swap words can fool detectors without fixing this underlying flatness.

## The approach: neutral-to-styled paired fine-tuning

The method that shows real results is fine-tuning on a paired corpus rather than prompting:

1. Take source text written in the target voice (pre-2022 human writing)
2. Strip each sample down to flat, neutral phrasing — removing tone, rhythm, and personality
3. Pair the neutral version with the original styled version
4. Fine-tune a model to map neutral text back to the styled version

This produces more consistent tone matching across long-form content than either prompting or single-pass rewriting, because the model learns the transformation pattern rather than imitating a handful of examples.

## Pre-2022 corpus sources

The goal is human writing from before LLM chatbots went mainstream (pre-2022), so the source text isn't already contaminated with AI-flavored patterns.

### General web text, date-filterable

| Source | What it is | Link |
| --- | --- | --- |
| Common Crawl | Monthly snapshots with CDX indices; specific months from 2018-2021 can be pulled directly. WET files are text-only, already extracted. | [commoncrawl.org](https://commoncrawl.org) |
| C4 (allenai/c4) | Built from the April 2019 Common Crawl snapshot, already cleaned of gibberish and non-English text. Loadable via the Hugging Face `datasets` library or Git LFS. | [huggingface.co/datasets/allenai/c4](https://huggingface.co/datasets/allenai/c4) |

### Blog and long-form personal writing

| Source | What it is | Link |
| --- | --- | --- |
| Blog Authorship Corpus | Real personal blog posts with metadata (age, date, occupation), usable for research purposes. | [huggingface.co/datasets/barilan/blog_authorship_corpus](https://huggingface.co/datasets/barilan/blog_authorship_corpus) |
| Common Corpus (PleIAs) | Large curated public-domain collection including newspapers and books; useful as a style-neutral baseline. | [huggingface.co/datasets/PleIAs/common_corpus](https://huggingface.co/datasets/PleIAs/common_corpus) |

**Caveat:** none of these are LinkedIn-shaped — they're general web or personal-blog voice, not professional-post voice. Getting closer to a LinkedIn-specific target likely means filtering these snapshots down to blog and newsletter platform domains (Blogspot, WordPress, Medium, Substack) using the WAT metadata files, or separately sourcing archived professional blogs from that era.

## Build plan

1. Pull a small test sample first (a few hundred posts from the Blog Authorship Corpus, or a filtered C4 slice) before committing to a full download — validate the neutral-to-styled pairing approach at small scale
2. Build the neutralization step: use a model to strip a sample of pre-2022 posts down to flat, neutral phrasing
3. Pair neutral and original versions into a training set
4. Fine-tune on the pairs: neutral in, styled out
5. Hold out a test set and run stylometric checks (the same authorship attribution and verification methods the research paper used) on generated output, rather than eyeballing it
6. If targeting LinkedIn voice specifically, filter source corpora down to blog-platform domains before step 2, rather than using general web text as-is

## Further research: implementations and detection metrics

### Existing style-transfer implementations

Most open code targets formality or bias-neutralization rather than pure authorial voice, but a couple are directly relevant: TinyStyler does few-shot text style transfer using authorship embeddings, and Fast Forward Labs' text-style-transfer includes reusable modules for style intensity classification and content preservation scoring — useful for checking that your fine-tuned output kept the meaning while changing the voice.

### Stylometric detection tools for validating output

Stylometry — quantifying vocabulary, syntax, and punctuation patterns to fingerprint a writer — is the standard way to check whether generated text actually reads as human. Recent research found that while AI-generated text is stylistically uniform, human writing is marked by variability and individuality, which is exactly the gap a fine-tuned model needs to close. On the tooling side: StyloMetrix is an open-source library used in recent stylometry research to extract linguistic, grammatical, and syntactic features as numeric scores. For quick checks, GitHub's stylometry topic page lists several transformer-based and n-gram tools built specifically to compare human versus LLM writing.

The practical workflow: fine-tune, generate a sample, run it through a stylometric feature extractor alongside real pre-2022 human samples, and check whether the feature distributions overlap — that's a harder bar to clear than fooling a detector, and closer to what you're actually after.

## Testable hypothesis: do voice-trained models write more human-like text?

The hypothesis: models built or tuned for conversational voice interaction may produce more human-sounding written text than text-only frontier models, because they're trained on real spoken exchanges rather than purely written corpora. Research on spoken dialogue systems supports part of this — real speech conversation data can provide more natural, spontaneous behaviors such as pauses and interruptions that don't show up in written training data — but that work targets naturalness of spoken output, not written prose, so whether it carries over to text on the page is unconfirmed and worth testing directly.

**Proposed test:** run the same writing prompt (a LinkedIn-style piece, ideally one already used to test other models) through a voice/conversational-tuned model and compare the output against the standard text-frontier models already in scope, using the same stylometric checks described above (feature-distribution overlap against real pre-2022 human samples, plus a read for disfluency-style looseness that plain text models tend to lack).

**Candidate model:** Gemini 3.8 Live. Google's voice-specific model (distinct from the text/coding-focused Gemini 3.8 Flash) is built for natural spoken conversation — it processes visual input in near real-time and automatically detects and transitions between 97 supported languages mid-conversation. The Extended Thinking variant took the number one spot on Artificial Analysis's Speech to Speech Quality Index at 82.6, a score built from conversational coherence, natural prosodic cadence, acoustic clarity, and resilience. Important caveat: that score measures how it sounds when speaking, not how its written text reads on a page — there's no existing benchmark for its written human-likeness, which is exactly the gap this test would fill.

Sid's hypothesis: if a model sounds more human in speech, there's no obvious reason its written output shouldn't also read more human — the same underlying training on real human conversational exchange should shape both the acoustic delivery and the word choice, phrasing, and rhythm of what it writes. Worth testing directly rather than assuming either way.

**Status:** not yet run — flagged as the next experiment once a candidate voice model is confirmed and accessible for text-generation testing.

---

## Build log: what actually happened (Sep 21 to Sep 30, 2026)

*Raw material for a long-form write-up. Numbers are real and come from `pipelines/human-like-writing/results/`. Technical detail lives in `CONTEXT.md` and `pipelines/human-like-writing/LORA_FINETUNING_COURSE.md`.*

### Correction to the method above

The "neutral-to-styled" pairing described earlier in this piece turned out to be the wrong target. Flattening human text with an LLM and training the model to restore it teaches the model to undo *one specific flattening transform*. It does not teach it to rewrite genuinely AI-generated prose, which has different tells. The fix, borrowed from published AI-vs-human corpora (HART Type-3, MAGE): pull only a topic from each human text, have a different LLM write fresh on that topic with no access to the original's phrasing, and pair that fresh AI text with the real human text.

### The versions

| Version | Data | What we learned |
| --- | --- | --- |
| v1 | 1,861 neutral→styled pairs | Stylometry improved 5.4→6.6/9, but on text it had never seen, the model **echoed the input back byte-for-byte**. Good metric, broken model. |
| v2 | 1,199 topic-matched fresh-AI→human pairs (AI side by Gemma, a different model family than the Qwen being trained) | Stylometry *dropped* to 4.6/9, but the echo was gone: 0 identical leading characters on both out-of-distribution tests. First real rewrite. |
| v3 | Same as v2, 4× context window | No clear gain. Useful negative result. |
| v4 | 24,604 pairs from 7,933 articles (20× scale-up, paragraph-aligned chunking keeping 99.9% of text) | Hit two real bugs (below). Loss curve looked flat, yet base→adapted stylometry went **6.0→8.6/10** on the same inputs, echo-test passed, and the base model's em-dash habit mostly disappeared. |
| v5 | Same data, corrected training schedule | Stopped at iteration 500. Great metrics, but outputs looped and commented on themselves: 72% of examples had their endings truncated (story 7). |
| v6 | Only the 5,779 examples that fit whole inside 1,024 tokens | Stopped at iteration 1320 of 2000 on purpose: each later checkpoint sounded more human and kept less of the input (at 1250 it answered one probe with a single snarky line instead of rewriting it). Kept iteration 750 as the working adapter. At iteration 750 it was the first version that reliably stops cleanly: 6/7 clean outputs vs v4's 4/7, and stylometry 8.4/10 vs v4's 8.0 under identical sampling. New weakness: it condenses and drops details (story 8). |

### Stories worth telling

**1. The metric that lied.** v1 scored better than v2 on stylometry and was the worse model. It had learned to copy. The only thing that caught it was feeding it text from outside the training pipeline, including a real LinkedIn post of mine ("Build backwards from the pain"). Lesson: keep one test the training process never touched, and trust it over the dashboard.

**2. The wall that wasn't ours.** Every attempt to train at 2,048+ tokens crashed with a Metal out-of-memory error at the exact same line. We changed one variable at a time (sequence length, layer count, outlier records) until only one explanation remained, then found it reported upstream: a known MLX bug for this model architecture (`ml-explore/mlx-lm#1206`, `ml-explore/mlx#3539`). Training is capped at 1,024 tokens on this stack. Not a settings mistake, a real wall.

**3. The silent NaN.** Turning on prompt masking (grade the model only on its rewrite, not on repeating its input) is the right idea. But masking happens *after* truncation, so 807 of 21,371 examples, whose prompt alone exceeded 1,024 tokens, were left with zero tokens to learn from. Zero divided by zero doesn't crash in floating point. It becomes NaN, quietly, at iteration 40. A tokenizer check that "ran fine" had also returned garbage lengths (2 tokens for a full article) because it was the wrong loader. Lesson: running without an error is not the same as being right.

**4. The number that changed meaning.** After masking, starting loss dropped from 3.49 to 2.2 before a single training step. Nothing improved. We had changed what "loss" measures. Any before/after chart across that change is apples to oranges.

**5. The run we misjudged.** The AI agent running training concluded one learning rate was "unstable" and another had "plateaued." Then it read the trainer source: with gradient accumulation set to 4, 520 iterations meant only ~130 actual weight updates. The model had barely trained, and we'd been reading noise. "Change one variable at a time" had gone into our internal course that same day, and then five had changed at once. v5 fixes the schedule: real updates every step, warmup, cosine decay, and a validation set eight times larger so the curve can actually be trusted.

**6. The punchline for writers.** Even the barely-trained v4 adapter cut the base model's em-dash overuse (z-score +5.63 → −0.20 on one sample). The single most obvious AI tell in this project was also the easiest for a small adapter to unlearn.

**7. The bug the numbers couldn't see.** v5's first real checkpoint (iteration 250, real weight updates this time, not v4's ~130) scored *well* on every number we track: stylometric overlap 8.8/10, no verbatim echo on either out-of-distribution test. Reading the actual output told a different story. On the real LinkedIn post, it rewrote the piece correctly, then kept going — started commenting on its own rewrite ("The main reason it might feel AI-generated is that it is a bit too perfect"), then got stuck looping one sentence ten-plus times. Same failure on the second test probe.

The cause: **72% of training examples (14,785 of 20,564) were longer than the 1,024-token training window**, so their endings were silently cut off during training. The model rarely saw what a clean ending looks like, so it learned that rewrites trail off into commentary and repetition instead of stopping. Val loss had also been quietly rising the whole time (2.363 → 2.422 → 2.439 over 500 iterations) — a real signal, just one that needed the failing generations to explain *why* it was rising.

Two dashboard metrics said the model was fine. Reading five paragraphs of its actual output said otherwise. v6 trains only on the 5,779 examples (of 20,564) that fit completely inside the token window, so every single example teaches a clean ending. Smaller corpus, cleaner signal.

**Lesson 8, the one that mattered most this week: metrics tell you the shape of a problem, they don't tell you the problem.** Two different automated checks passed a model that couldn't stop talking. The only thing that caught it was reading the words.

**8. The fair fight, and what the model learned from the internet's footers.** Early scores weren't comparable: some checkpoints were scored with greedy decoding (always pick the single likeliest word, which is prone to loops), others with sampling. So we re-ran v4 and three v6 checkpoints the same way (temperature 0.7, same seed, same 7 prompts) and counted what a reader would notice: loops, footers, whether the post ended, and whether 8 concrete details from the real LinkedIn post survived ("three pounds," "seventeen," "Bessemer," the brown cartons, and so on).

| | v4 final | v6 @ 250 | v6 @ 500 | v6 @ 750 |
| --- | --- | --- | --- | --- |
| Stylometric overlap | 8.0/10 | 7.6 | 7.2 | 8.4 |
| Clean outputs (no loops, no footers) | 4/7 | 4/7 | 3/7 | 6/7 |
| Worst repeated sentence | 4× | 6× | 70× | 1× |
| Real post: details kept | 0/8 | 4/8 | 0/8 | 3/8 |
| Real post: ending | ran out of tokens mid-sentence | "Subscribe / Share" | replaced the whole post with "Thanks for reading!" | ended cleanly |

Three things came out of this. First, v4, the version we had called a success, never learned to stop. On the real post it drifted into "And they did. And they came back. And…" until it hit the length limit, keeping none of the eight details. Its stylometry was fine because it scores only the first 100 words. Second, training doesn't improve smoothly. The iteration-500 checkpoint was worse than 250 and 750 on almost every row. Picking checkpoints by reading output, not by step count, is the job. Third, the model faithfully learned things from the human writing we never meant to teach: about 10–15% of the human targets end in Substack boilerplate ("Subscribe," "Share," "Thanks for reading"), and the model reproduces it. Human-written doesn't automatically mean clean training data.

The trade-off that's left is about detail. v6 now stops like a writer, but it condenses: 64% of the original length, 3 of 8 details kept, a couple of invented closing lines. Our pairing, fresh AI text on the same topic matched to the real human text, never rewards keeping the input's facts, because the human target never contained them. The next fix is in the data, not the settings: strip the footers, and add pairs that reward keeping every fact while changing the voice.

**Lesson 9: when the metric plateaus, the remaining problems are in what the data teaches, not how hard you train.**

## Build log, part 2: v7 and v8, the cloud detour and the long run (Oct 1 to Oct 23, 2026)

*Same rule as above: numbers come from `pipelines/human-like-writing/results/` and the training logs. Chronological detail is in `CONTEXT.md`; the cloud attempt is in `pipelines/human-like-writing/cloud/HANDOFF_2026-10-02.md`; the checkpoint-selection method is `pipelines/human-like-writing/select_checkpoint.py`.*

### The versions, continued

| Version | Data | What we learned |
| --- | --- | --- |
| v7 | 26,447 train / 2,938 valid, a mix of topic-matched and fact-preserving "flatten" pairs, every example fits in 4,096 tokens | Never trained to the end (rented-GPU attempt died at step 120 of 500). A later audit found the validation split leaked: 2,578 of 2,938 validation targets were identical to training targets and 2,918 shared a training article. Any validation curve from it would have looked great and meant nothing. |
| v8 | 13,225 train / 1,634 valid, fact-preserving pairs only, split by article with zero article or text overlap | One full pass: 13,224 micro-batches (3,306 optimizer updates) at 4,096 tokens, about 38 hours on the laptop, finished clean. Eight checkpoints kept and evaluated. |

### Stories worth telling

**9. The $118 swap.** OpenRouter credits ran out mid-run: 13,788 of 15,131 chunks failed with HTTP 402. We switched to another model without pricing it first. It cost $1.50 / $7.50 per million tokens in/out versus DeepSeek's $0.21 / $0.31: about $118 projected for the rest of a job budgeted at $10-15 total. Stopped after roughly 196 pairs (a few cents), then picked a model at $0.25 / $1.50 (about $23). Lesson: price a model swap before launching it, not after.

**10. Rent a GPU, spend a day on plumbing.** A known MLX limit capped local training at 1,024 tokens, so v7 went to a rented A100. In order, none of it visible in advance: the provider only accepts account SSH keys from its dashboard, and only new pods pick them up; the pod's driver supported CUDA 12.4 while the image shipped CUDA 12.8 PyTorch; the fast-training library hung compiling (32 compile workers, load average 300, GPU at 0%) so we dropped it for the plain stack; that library's pre-quantized checkpoint crashed the plain loader silently, so we switched to the official full-precision weights; an 80 GB disk filled during the 55.6 GB download; and the cheaper "community" pods restarted silently, twice, mid-load, so we paid $1.59 an hour instead of $1.19 for the secure tier. A day of work. No model.

**11. The ETA that was wrong by 4x.** In Hugging Face, a "step" is an optimizer step. With gradient accumulation 4, "2,000 steps" meant 8,000 forward and backward passes: about 38 hours, not the 9 we told ourselves. The same trap made the first loss line look missing for 11 minutes (logging every 10 optimizer steps is 40 micro-batches), which produced three wrong fixes (a reporting setting, a progress-bar callback, output buffering) before plain arithmetic explained it. MLX counts the other way: its `iters` are micro-batches. Lesson: write "optimizer steps x accumulation" next to every estimate.

**12. Seventy minutes of a busy GPU doing nothing useful.** At step 125 the run went silent: process alive, GPU at 100%, no log line. It was evaluating on all 2,938 validation examples, one at a time, at 4,096 tokens. We waited far past any sensible limit before killing it at step 120 of 500. No checkpoint had been written, so nothing was salvageable. Lesson: "the GPU is busy" does not mean "it is making progress." Cap the eval set (about 40 examples) and run one eval pass in the smoke test.

**13. The wall that moved.** Story 2 said training was capped at 1,024 tokens. Later a process-local patch that checkpoints the model's recurrent layer every 32 tokens let the same laptop train at 4,096; 32 numerical comparisons of outputs and gradients matched. The old ceiling described one execution path, not the hardware, and the upstream issue we had blamed was closed with no confirmed leak. A separate trap: the standard compiled trainer spent over ten minutes traversing the deep checkpointed graph with no step completed; the eager path fixed it. Lesson: retest a wall once you understand it better.

**14. How a checkpoint becomes "best" by accident.** After v8 finished, one checkpoint (step 1,652) started being called the best across several documents. Nobody had picked it. It was simply the first one evaluated, so it became the v8 entry in the cross-version table and the model used for the real-article test. The written evaluation said something else: a shortlist of three, no winner, semantic audit still to do. Lesson: record who decided and by what rule, not just the name that stuck.

**15. The best loss lost.** The checkpoint with the best validation loss (step 13,216, loss 1.678) copied the source the most (16 of 24 flagged) and kept fewer facts (recall 0.974 against 0.983 at step 1,652). Same shape as stories 1 and 7: the dashboard number and the writing disagree.

**16. Twenty-four examples hid the bug, a hundred found it.** The first eval used 24 held-out examples and looked clean. Re-running three finalists and the unadapted base model on 100 exposed runaway repetition (one output repeated "Camille Fournier" until it hit the length limit): one or two per checkpoint, none for base. A repetition penalty of 1.1 removed every one with no loss in fact recall; 1.2 started hurting recall. So it was a decoding setting, not a training flaw. The automated checkers were wrong in both directions: one flagged a "subscribe" footer that the source article itself contained; none caught the loops. Lesson: a 1-2% failure needs 100+ examples to show up, and the checker needs reading too.

| 100 held-out examples, loop-guarded | Fact recall | Copied the source (4-gram overlap) |
| --- | ---: | ---: |
| Base model, no adapter | 0.940 | 29% |
| v8 @ 1,652 | 0.972 | 53% |
| v8 @ 3,304 | 0.976 | 56% |
| v8 @ 9,912 | 0.973 | 51% |

**17. Freeze the rules, then break one honestly.** We wrote pass/fail gates before reading any output. They failed every checkpoint, because the base model's own recall (0.940) sat below our 0.97 bar. We changed that one gate to "at least base," said so, and left every other threshold alone. Then a Gemini judge compared the finalists in pairs, in both A/B orders (600 calls, about $3.95): 28-32, 28-35 and 30-30, with about 40% ties. Three checkpoints, statistically tied. The pick (step 9,912) came from a tiebreak (copy rate 51% against 53% and 56%), not from merit. Lesson: when the honest answer is "no measurable difference," say that.

**Lesson 10: measure at the size where the failure can show up, count in the framework's own units, and never mistake a busy machine for progress.**

**18. The fine-tune lost to the model it started from.** Same judge, same 100 examples, same loop guard. v8 @ 9,912 against the unadapted base model: 22-58 with 20 ties, base decisively better. The judge called base more natural 80% of the time (v8: 18%), more actually rewritten 66% (v8: 25%), and flagged fewer errors per rewrite (0.48 against 0.65, with v8 adding or distorting more: 0.55 against 0.40). Against v6 @ 750 it was a split: 36-25 with 37 ties, no decisive difference. v8 reads more natural (59% against 29%) and rewrites more (61% against 31%), but v6 makes fewer added or distorted claims (0.27 against 0.50).

The numbers explain the loss. v8 raised fact recall (0.973 against base's 0.940), but by copying: 51% of its outputs heavily overlap the source against 29% for base, and 73% for v6. Training on pairs whose AI side already contains every fact teaches the cheapest solution, which is to change little. Two caveats cut the other way. The judge is another LLM with its own taste, plausibly one that prefers polished model-style prose, and the stylometry check (closeness to real human writing) still favored the adapters over base (overlap 8.0-8.25 out of 10 against 7.17). So the dashboard and the judge disagree, and neither is a human. Lesson: a fine-tune has to beat the model you started from on the thing you care about, not just beat its own earlier checkpoints.

*Open as of Dec 4: a blind human read comparing v8 @ 9,912 against base and against v6 @ 750 (the existing sheet in `results/v8_selection_blind_review.md` compares two v8 checkpoints, which no longer answers the main question); whether the copying comes from the fact-only data, and whether a data change fixes it.*
