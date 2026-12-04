# Human-like Writing Fine-tune Evaluation

**Status:** v8 training and its within-run evaluation are complete. A common-protocol rerun for v4, v5, and v6 is running as of 2026-10-03. Its results belong in this document before selecting a cross-version winner.

## What is being measured

The task is to rewrite supplied material in a natural professional voice while retaining its factual content. No single metric establishes success. We evaluate four properties:

1. **Training validation loss:** fit to the held-out training distribution. It selects promising checkpoints, but does not prove factual retention or writing quality.
2. **Fact markers:** recall of numbers and distinctive name phrases from 24 deterministic, article-held-out inputs. This is a conservative proxy for factual retention.
3. **Output safety and copying:** terminal completion, footer leakage, repetition, output length, and source 4-gram overlap. High source overlap can mean factual fidelity, copying, or both; it needs review alongside output quality.
4. **Stylometry:** comparison of lightweight style features against the matching held-out human reference. It is a distributional similarity measure, not an authorship detector or quality verdict.

All v8 rows below use the same 24 held-out examples, generation prompt, temperature (0.2), top-p, and maximum output length. The current v4–v6 rerun uses exactly that protocol so results become comparable.

## z-score, in plain terms

For one writing feature, the z-score is:

`(output feature - human-reference mean) / human-reference standard deviation`

It says how many reference-standard deviations an output sits from the typical human value. A z-score of 0 matches the reference average; an absolute value around or below 1 is within an ordinary reference range. We average the *absolute* z-scores across features, so **lower is closer** to the reference distribution.

The features here are average sentence length, sentence-length variation, average word length, lexical diversity, hapax rate, function-word rate, and several punctuation rates. This measure can miss semantic errors, derivative prose, or awkward tone. It supports a judgment; it does not make one.

## v8: completed local full epoch

### Training execution

- Base model: local Qwen3.5 27B MLX model.
- Dataset: v8 fact-only corpus, 13,225 train / 1,634 validation examples, article-disjoint split.
- Sequence length: 4,096 tokens.
- Accumulation: 4 microbatches; 13,224 microbatches / 3,306 optimizer updates.
- Completion: 2026-10-03, exit code 0; 9,787,215 tokens; all nine saved adapter states passed finite-tensor checks.
- Runtime repair: the compiled MLX trainer recursed through the long checkpointed graph during `mx.compile`. The run used the new eager trainer, which preserves optimization semantics while avoiding global graph compilation. A four-longest-row probe completed first with peak memory 66.929 GB; the full run peaked at 64.318 GB.

### Training validation loss

| Checkpoint | Step | Validation loss |
|---|---:|---:|
| v8 0001652 | 1,652 | 1.707 |
| v8 0003304 | 3,304 | 1.719 |
| v8 0004956 | 4,956 | 1.757 |
| v8 0006608 | 6,608 | 1.724 |
| v8 0008260 | 8,260 | 1.724 |
| v8 0009912 | 9,912 | 1.725 |
| v8 0013216 | 13,216 | **1.678** |
| v8 final | 13,224 | 1.728 |

The best saved trainer validation score is checkpoint **0013216**, not the final adapter. The late final change is worse by this metric, which is a reason to compare checkpoints rather than automatically use final weights.

### v8 held-out generation results

| Candidate | Marker recall | Complete / 24 | High source-copy / 24 | Style overlap / 10 | Mean abs z-score |
|---|---:|---:|---:|---:|---:|
| Base | 0.962 | 23 | **6** | 7.17 | 0.817 |
| 0001652 | 0.983 | 23 | **12** | 8.00 | 0.677 |
| 0003304 | **0.988** | 23 | **12** | 7.92 | 0.706 |
| 0004956 | 0.985 | 23 | **12** | 7.75 | 0.696 |
| 0006608 | 0.983 | 23 | 15 | 7.71 | 0.720 |
| 0008260 | 0.983 | 23 | 14 | 7.92 | 0.689 |
| 0009912 | 0.983 | 23 | **12** | 8.12 | 0.694 |
| 0011564 | 0.974 | 23 | **12** | 7.96 | 0.718 |
| 0013216 | 0.974 | 23 | 16 | 7.96 | **0.643** |
| final | 0.983 | 23 | 15 | **8.25** | 0.648 |

No v8 candidate emitted a footer or repetition-loop flag. All candidate adapters improve simple fact-marker recall and stylometric similarity over base. They also increase source 4-gram overlap, so stronger factual retention comes with a copying risk that requires semantic review.

### Current v8 interpretation

- **0003304** is the best fact-marker candidate and ties for the lowest source-copy count among the stronger factual candidates.
- **0001652** is similarly low-copy and has stronger stylometric proximity than 0003304.
- **0013216** has the best trainer validation loss and lowest mean absolute z-score, but its marker recall is lower and its copying flag count is highest.
- **Final** has the highest style overlap but has no trainer-loss advantage over its preceding checkpoint and retains a high copy-flag count.

The leading practical shortlist is therefore **0001652**, **0003304**, and **0013216**. A source/reference/output semantic audit should decide between them; no metric supports declaring a definitive production winner yet.

## Prior iterations: historical evidence only

The following were produced with different prompts, data, held-out sets, output lengths, and/or tests. They are useful diagnostics but cannot be ranked directly against v8.

| Iteration | Historical result | Interpretation |
|---|---|---|
| v4 final | Validation loss moved roughly 2.197 → 2.192 → 2.294; older stylometry was roughly 8.0–8.6/10 depending on script | Mildly regressing fit late in run; some improved style evidence, insufficient comparable fact evidence. |
| v5 @250 | 72% of original samples exceeded 1,024 tokens; legacy output showed looping/commentary despite stylometry 8.8 | Training signal was compromised by truncation; reject as a deployment candidate. |
| v6 @250–1250 | Validation loss: 2.486, 2.453, 2.393, 2.348, 2.374. Older test chose @750 as a balance; @1250 had a hostile remote-probe response | Better fit through @1000, but topic-matched training pairs did not reward fact preservation. It is not proven fit for the present goal. |

## How the comparison will become valid

The running `evaluate_v8_legacy_checkpoints.sh` evaluates v4, v5@250, and v6@250/500/750/1000/1250 against the 24-item v8 suite. It holds generation parameters, reference set, retention proxies, copy checks, and stylometry fixed. We will then compare the same five columns used above.

Even that comparison has limits: adapter training corpora differ, and 24 examples give a directional ranking rather than production proof. The final decision should use a blinded audit of semantic preservation, added claims, omissions, naturalness, and copying on a larger frozen set.

## Evidence locations

- Training log: `pipelines/human-like-writing/training_v8_full_epoch_eager.log`
- v8 outputs and metrics: `pipelines/human-like-writing/results/v8_*_v8_eval.json`
- Stylometry: `pipelines/human-like-writing/results/v8_stylometry.json`
- Common-protocol legacy rerun log: `pipelines/human-like-writing/training_v8_legacy_eval.log`
- Evaluation code: `pipelines/human-like-writing/evaluate_v8.py`, `evaluate_v8_checkpoints.py`, and `stylometry_v8.py`
