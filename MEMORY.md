# Project tracker: Human-Like AI Writing

Running record of what's an idea vs. what's actually built and verified.
Source of truth for status; update as work progresses.

## Done (built + verified)

- **fetch_corpus** — pulls real pre-2022 text from `allenai/c4` (April 2019
  Common Crawl snapshot) via HF's public `datasets-server` REST API.
  Verified against live data, not mocks.
- **filter_domains** — filters fetched records to blog/newsletter platform
  domains (Blogspot, WordPress, Medium, Substack, Typepad, Tumblr).
- **neutralize** — strips styled text to flat/neutral phrasing. Two modes:
  real (calls Anthropic Messages API) and `--mock` (rule-based heuristic,
  offline-only, explicitly not a substitute for the real thing).
- **build_dataset** — pairs neutral/styled text, drops empty/no-op pairs,
  shuffles (fixed seed), splits train/val.
- **prep_finetune** — converts pairs to chat-format JSONL
  (`{"messages": [...]}`), provider-agnostic; actual fine-tuning job
  submission is left to the provider's own tooling, not automated here.
- **evaluate / stylometry** — extracts 10 lightweight stylometric features
  (sentence length, word length, type-token ratio, hapax ratio,
  function-word rate, punctuation rates) and z-scores generated text
  against a human reference distribution.
  - Bug fixed: zero-variance features were falsely counting as overlap —
    now flagged non-informative and excluded.
  - Bug fixed: type-token/hapax ratios are length-sensitive — added
    `--truncate-words` to length-match before scoring (measured overlap
    went 5.6/10 → 7.0/10 on the same sample once fixed).
- **cli** — wires all 6 stages together in plan order; 22 unit tests pass.
- Writing post published: `writing/human-like-ai-writing-corpus-and-finetuning-plan.md`.

## Known corners cut (documented, not hidden)

- Only C4 is wired up as a corpus source — post also names Common Crawl
  (raw), Blog Authorship Corpus, and Common Corpus (PleIAs) as options.
- No LinkedIn-specific corpus — filter_domains gets closer (blog/newsletter
  platforms) but isn't a professional-voice source.
- Stylometry is a lightweight 10-feature stand-in, not the full
  authorship-attribution/forensic-linguistics method the source paper
  ("Catch Me If You Can? Not Yet") or StyloMetrix use.

## Not yet done / open

- **Real neutralization at scale** — the live (non-mock) neutralizer has
  only been used in small manual tests; needs an API key configured in
  the environment (not pasted into chat) to run on a full corpus.
- **Fine-tuning has been run (v1 to v8); the open question is which
  adapter to ship.** v8 (13,224 micro-batches at 4,096 tokens, finished
  2026-10-03) has eight checkpoints; on 100 held-out examples 1,652 /
  3,304 / 9,912 are statistically tied under a Gemini pairwise judge
  (2026-10-23), pick by tiebreak is 9,912. Still open: v8 vs base and vs
  v6 @ 750 under the same judge, and a blind human read. The journey is
  written up in `writing/human-like-ai-writing-corpus-and-finetuning-plan.md`
  (Build log parts 1 and 2); chronological detail is in `CONTEXT.md`.
- **Voice-model hypothesis, entirely untested.** Candidate: Gemini 3.8
  Live (voice/conversational-tuned) vs. text-frontier models, compared
  via the same stylometric overlap check. No code exists for this yet.
  Flagged in the post as "next experiment once a candidate voice model
  is confirmed and accessible for text-generation testing."

## Ideas (not committed to, just surfaced)

- Sourcing archived professional/LinkedIn-era blogs directly instead of
  filtering general web snapshots, to get closer to a professional-voice
  corpus.
- Using WAT metadata files (Common Crawl) to do domain filtering
  upstream of the fetch step, rather than post-filtering JSONL.
