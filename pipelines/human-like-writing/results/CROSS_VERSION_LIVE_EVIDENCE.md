# Live Cross-version Evaluation Evidence

**Generated:** 2026-10-03. The v4/v5 results below and v8-0001652 use the same fixed 24-example, article-held-out evaluation suite, system prompt, generation temperature (0.2), top-p (0.9), and maximum output length (1,400 tokens).

## Exact shared-suite results

| Candidate | Fact-marker recall | Complete outputs | High source-copy flags | Footers | Repeated tails | Mean length ratio |
|---|---:|---:|---:|---:|---:|---:|
| v4 final | 0.970 | 22/24 | 14 | 0 | 0 | 1.137 |
| v5 checkpoint 250 | 0.977 | 20/24 | 13 | 0 | 0 | 1.187 |
| v8 checkpoint 0001652 | 0.983 | 23/24 | 12 | 0 | 0 | 0.965 |

## What the fields mean

- **Fact-marker recall**: fraction of numbers and multiword name phrases present in the input that also occur in the generated output. It is an automated proxy for retention, not complete semantic verification.
- **Complete outputs**: output ended with terminal punctuation.
- **High source-copy flag**: the output and source had 4-gram Jaccard similarity above 0.35. Lower is preferable when factual retention is otherwise similar; it is a flag for review rather than proof of copying.
- **Mean length ratio**: output character count divided by input character count. Values above 1 indicate expansion.

## Evidence files

- **v4 final**: `results/v8_legacy_v4_v8_eval.json`
- **v5 checkpoint 250**: `results/v8_legacy_v5_250_v8_eval.json`
- **v8 checkpoint 0001652**: `results/v8_0001652_v8_eval.json`
- Evaluation implementation: `../evaluate_v8.py`
- Legacy-run log: `../training_v8_legacy_eval.log`

## Supported conclusion so far

On this shared evaluation, v8 checkpoint 0001652 has the strongest marker retention (0.983), the most complete outputs (23/24), and the fewest high-copy flags (12) of these three. v4 is less complete and has more copy flags. v5 is less complete, expands text substantially, and has more copy flags.

The running evaluation has not yet completed v6 checkpoints. These results establish the comparison for v4 and v5 only; they do not yet establish the best version across every retained run.
