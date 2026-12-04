# Human-Like Writing v3 Improvement Plan

## Objective

Train a rewrite adapter that turns AI-generated prose into natural human-like
prose while preserving the input's meaning, facts, entities, numbers, and
intent. A model advances only when it passes both style and preservation
criteria on a fixed, unseen evaluation suite.

## Current Baseline

`adapters_v2/` is the baseline. It was trained on 1,199 topic-matched
Gemma-generated AI/human pairs and fixes v1's out-of-distribution echoing.
Its held-out stylometric overlap is 4.6/9 across five examples. Its pair
construction gives the generator only a one-to-two-sentence topic brief, so
the source and target can differ in factual detail. That is the main risk to
resolve before scaling training.

## Research Basis and Correction

The v2 use of HART Type-3-like topic generation is useful for avoiding phrase
leakage and for creating a hard cross-model evaluation condition. It does
**not** by itself validate topic-only pairs as training supervision for a
fact-preserving rewrite model: HART and MAGE are machine-text detection
benchmarks, not controlled rewriting datasets.

This plan therefore treats the work as text style transfer, whose quality has
three independent dimensions: style change, semantic preservation, and
fluency. The dataset must preserve a structured content representation; the
evaluation must use both automatic semantic checks and blinded human review.
Cross-encoder or bidirectional-entailment measures are preferred over
BLEU-like word-overlap scores for automatic semantic checks. MAGE-style
unseen-domain and unseen-model splits remain valuable as an external
robustness evaluation, not as the training-pair construction method.

## Success Criteria

| Dimension | Release gate | Measurement |
| --- | --- | --- |
| Meaning preservation | No critical factual error in 95% or more of evaluation outputs | Structured fact comparison plus human review |
| Completeness | No truncated output; output covers all required claims in 98% or more of cases | Completion and claim-coverage checks |
| Rewrite behavior | No near-verbatim echo in 99% or more of cases, except quoted material | Normalized sequence-overlap check plus review |
| Style | Improves the fixed-suite stylometric score over the base model and v2 | Existing stylometry plus em-dash and repetition metrics |
| Human preference | Rewritten output preferred over the base model's output in at least 60% of blinded comparisons | Two independent raters, adjudication on disagreement |
| Robustness | Meets the preceding gates for inputs from at least three generator models and every length bucket | Per-slice report |

The first evaluation pass establishes baseline values. The numeric gates can be
tightened after that pass if they prove too weak to distinguish acceptable from
unacceptable output.

## Target Data Flow

```mermaid
flowchart LR
    H[Pre-2022 human source] --> F[Extract structured fact brief]
    F --> G[Cross-model AI generator]
    G --> P[AI input plus human target]
    H --> P
    P --> V{Automated pair validation}
    V -->|pass| D[Versioned training dataset]
    V -->|fail| R[Reject or regenerate]
    D --> T[Qwen LoRA training]
    T --> E[Fixed evaluation suite]
    E -->|all gates pass| C[Candidate adapter]
    E -->|any gate fails| I[Inspect failing slice]
    I --> F
```

## Work Plan

### Phase 0 — Freeze a trustworthy evaluation suite

**Outcome:** A versioned suite that cannot be altered during model selection.

1. Create `data/eval_v1/` with at least 150 records, excluded from all corpus
   generation and training.
2. Split it across short (under 250 words), medium (250–700), and long
   (701–1,500) inputs; include narrative, professional update, explanatory,
   persuasive, and personal-essay genres.
3. Generate source inputs from Gemma, Claude, GPT, and Qwen where access is
   available. Keep Qwen-generated examples in evaluation only when evaluating
   the Qwen adapter; do not mix them into its training corpus.
4. Add 20 hand-authored challenge cases with dense facts, dates, numbers,
   direct quotes, lists, and deliberately AI-sounding constructions.
5. Store each record with `id`, `input`, `required_facts`, `protected_spans`,
   `genre`, `length_bucket`, and `source_generator`.
6. Record outputs from the unadapted base model and `adapters_v2/` before any
   v3 work. These are immutable comparison baselines.

**Exit gate:** all 150 records validate as JSON, contain required facts, and
are not present in any training or corpus-generation inputs.

### Phase 1 — Replace topic briefs with fact-aligned generation briefs

**Outcome:** Training pairs preserve content while still presenting a genuine
AI-to-human rewrite task.

1. Add a `fact_brief` stage after corpus filtering. It extracts structured
   JSON: central claim, entities, dates, quantities, causal relationships,
   chronology, direct quotes, audience, and required details.
2. Have the cross-model generator write deliberately conventional AI prose
   from that brief. Require every fact, forbid unsupported additions, and
   prohibit copying distinctive source phrases except protected quotations.
3. Retain both `fact_brief` and generator metadata in each pair so failures
   remain traceable.
4. Add deterministic checks for malformed JSON, missing output, truncation,
   duplicate IDs, and unsafe length ratios.
5. Add a semantic validator that compares the generated AI text with the
   fact brief and returns `pass`, `regenerate`, or `reject`, with reasons.
6. Generate a 100-pair pilot first. Manually inspect 25 random pairs and all
   failed validator cases before generating the full corpus.

**Exit gate:** at least 90% of the pilot passes automated validation, and
manual review finds no critical fact mismatch in 25 sampled passing pairs.

### Phase 2 — Build the v3 corpus

**Outcome:** A broad, clean, reproducible training set.

1. Expand from 1,199 pairs to 5,000–10,000 accepted pairs, retaining longer
   sources when they meet the length policy rather than dropping all text over
   1,800 characters.
2. Balance the corpus by genre, length, and factual density. Set per-slice
   minimums before generation so a plentiful general-web source does not
   dominate.
3. Use at least two non-Qwen generator models. Record model, prompt version,
   temperature, and generation date per example.
4. Deduplicate human sources and near-duplicate AI inputs across train,
   validation, and evaluation sets.
5. Split by source document before generation-derived variants are assigned,
   preventing related content from leaking into validation.
6. Save manifests with corpus version, source hashes, acceptance/rejection
   counts, validation reasons, and split seed.

**Exit gate:** corpus-size target met; each planned slice meets its minimum;
no source or near-duplicate leakage is found across splits.

### Phase 3 — Make generation and training length-aware

**Outcome:** Complete outputs without uncontrolled expansion or truncation.

1. Change inference helpers to set the token budget from input length, capped
   by the model context window, rather than using the current fixed 900-token
   limit.
2. Detect likely incomplete endings and retry or flag them; do not score
   truncated output as a normal result.
3. Add the rewrite contract to the training system prompt: preserve facts,
   retain quotations and numbers, do not add claims, and write naturally.
4. Train a small pilot adapter on the fact-aligned 100-pair pilot to confirm
   format, loss behavior, and output completion before the full run.
5. For the full corpus, compare 600, 1,000, and 1,500 iterations using the
   same adapter architecture and fixed evaluation suite. Do not select based
   on training or validation loss alone.

**Exit gate:** pilot produces complete outputs for all evaluation probes and
shows no systematic factual substitutions.

### Phase 4 — Evaluate candidates systematically

**Outcome:** A decision report that identifies the best adapter and its known
failure slices.

For each candidate and the two frozen baselines, produce one report with:

1. **Fact preservation:** claim coverage, entity/number/date retention,
   unsupported-claim count, and manual review outcomes.
2. **Rewrite behavior:** normalized n-gram overlap, longest-common-substring
   ratio, and a reviewed list of suspected echoes.
3. **Style:** existing nine stylometric features, em-dash rate, sentence
   length variation, repetition, generic-transition rate, and length ratio.
4. **Blind human evaluation:** show randomized, unlabeled candidate outputs
   to two raters. Ask separately whether the prose sounds natural and whether
   it preserved meaning. Adjudicate disagreements.
5. **Slice analysis:** report every metric by generator, genre, length bucket,
   and factual-density bucket. A strong average cannot conceal one failing
   slice.

**Exit gate:** candidate meets every Success Criteria threshold and has no
unresolved critical failures in any slice.

### Phase 5 — Package and maintain the winning model

**Outcome:** A reproducible adapter release.

1. Preserve the selected adapter under a versioned path such as
   `adapters_v3_fact_aligned/`; never overwrite `adapters_v2/`.
2. Commit or otherwise version source code, prompt templates, manifests,
   evaluation suite, training command, dependency versions, and final report.
3. Update `README.md` and `pipelines/human-like-writing/README.md` so they
   describe the corrected AI-to-human pipeline and remove the stale claim
   that no fine-tuning run has occurred.
4. Add regression checks for pair schema, fact-validation logic, split
   isolation, completion detection, and evaluation calculation.
5. Keep a small permanent canary suite that runs before publishing later
   adapters.

**Exit gate:** a clean machine can reproduce the dataset manifest, training
command, evaluation report, and adapter selection decision.

## Implementation Sequence

| Order | Deliverable | Depends on |
| --- | --- | --- |
| 1 | Evaluation schema and frozen `eval_v1` set | None |
| 2 | Fact-brief extraction and validator | Evaluation schema |
| 3 | 100-pair fact-aligned pilot | Fact brief and validator |
| 4 | Pilot inspection and threshold calibration | Pilot corpus |
| 5 | Full v3 corpus and split manifests | Calibrated validator |
| 6 | Length-aware inference and pilot adapter | Full corpus format |
| 7 | Training sweep | Pilot validation |
| 8 | Automated and blinded evaluation report | Frozen evaluation suite |
| 9 | Versioned adapter release and documentation | Candidate passes gates |

## Decisions Already Made

- Continue with Qwen3.8-27B as the fine-tuned model for this iteration.
- Keep `adapters_v2/` as the historical baseline; do not replace it.
- Use cross-model generation for Qwen training.
- Prioritize data quality and factual alignment before increasing iterations.
- Treat detector evasion as insufficient; naturalness and meaning retention
  are required together.

## Decisions Needed Before Implementation

1. Which external model APIs or local models are available for the two
   generator sources and for semantic validation?
2. Who will serve as the two blinded evaluators, and what is the practical
   review budget for 150 examples?
3. Is the desired target voice broad human prose, or should v3 focus on a
   specific professional/LinkedIn-like writing distribution?
