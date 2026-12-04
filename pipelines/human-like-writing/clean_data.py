"""Stage 3: Filter training pairs based on model verdicts.

Usage: python3 clean_data.py [--model qwen|gemma|both] [--threshold 0.5]
  --model: which judge(s) to use (default: both, requiring agreement)
  --threshold: fraction of judges that must say "keep" (default 0.5 = at least half)

Outputs:
  results/cleaned_pairs_v7.jsonl - filtered pairs
  results/clean_report.txt - summary stats
"""
import json
import sys
from pathlib import Path
from collections import Counter
import argparse

SRC = "data/corrected_pairs_qwen_corpus_v4flash.jsonl"
JUDGE_Q = "results/data_audit_judge.jsonl"
JUDGE_G = "results/data_audit_judge_gemma31b-mlx.jsonl"
OUT = "results/cleaned_pairs_v7.jsonl"
REPORT = "results/clean_report.txt"


def load_judges(models):
    judges = {}
    if 'qwen' in models:
        judges['qwen'] = {
            j['id']: j.get('keep')
            for l in open(JUDGE_Q) if (j := json.loads(l)) and 'parse_error' not in j
        }
    if 'gemma' in models:
        judges['gemma'] = {
            j['id']: j.get('keep')
            for l in open(JUDGE_G) if (j := json.loads(l)) and 'parse_error' not in j
        }
    return judges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='both', choices=['qwen', 'gemma', 'both'])
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    models = args.model.split('+') if '+' in args.model else [args.model]
    judges = load_judges(models)

    if not judges:
        print("No judge files found. Run: judge_data.py 1000 (and JUDGE_MODEL=./gemma31b-mlx judge_data.py 1000)")
        return 1

    pairs = [json.loads(l) for l in open(SRC)]
    by_id = {p['id']: p for p in pairs}

    kept = []
    reasons = Counter()
    for pair_id, pair in by_id.items():
        votes = sum(judges[m].get(pair_id) == True for m in judges)
        total = len(judges)
        if votes / total >= args.threshold:
            kept.append(pair)
        else:
            reasons[f"{votes}/{total} yes"] += 1

    Path('results').mkdir(exist_ok=True)
    with open(OUT, 'w') as f:
        for p in kept:
            f.write(json.dumps(p) + '\n')

    with open(REPORT, 'w') as f:
        f.write(f"Cleaned data report\n")
        f.write(f"==================\n\n")
        f.write(f"Judges: {', '.join(judges.keys())}\n")
        f.write(f"Threshold: {args.threshold} ({votes}/{total} judges must keep)\n\n")
        f.write(f"Original pairs: {len(pairs)}\n")
        f.write(f"Kept: {len(kept)} ({100*len(kept)/len(pairs):.1f}%)\n")
        f.write(f"Dropped: {len(pairs)-len(kept)}\n\n")
        f.write(f"Drop reasons:\n")
        for reason, count in reasons.most_common():
            f.write(f"  {reason}: {count} ({100*count/(len(pairs)-len(kept)):.1f}%)\n")

    print(open(REPORT).read())
    print(f"Cleaned pairs: {OUT}")


if __name__ == '__main__':
    sys.exit(main() or 0)
