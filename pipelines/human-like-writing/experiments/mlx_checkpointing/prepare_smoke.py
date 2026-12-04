"""Audit v7 with the trainer's tokenizer and select long, complete examples."""
import json
from pathlib import Path
from mlx_lm.tokenizer_utils import load
from mlx_lm.tuner.datasets import ChatDataset


def main():
    tokenizer = load(Path('qwen27b-mlx'))
    output = Path('experiments/mlx_checkpointing/data_smoke_4096')
    output.mkdir(exist_ok=True)
    report = {}
    for split, count in [('train', 32), ('valid', 8)]:
        rows = [json.loads(line) for line in Path(f'mlx_data_v7/{split}.jsonl').read_text().splitlines() if line.strip()]
        ds = ChatDataset(rows, tokenizer, mask_prompt=True)
        eligible = []
        oversized = empty = 0
        for i, row in enumerate(rows):
            tokens, offset = ds.process(row)
            if len(tokens) > 4096:
                oversized += 1
            elif offset >= len(tokens) - 1:
                empty += 1
            else:
                eligible.append((len(tokens), i))
        selected = sorted(eligible, reverse=True)[:count]
        if len(selected) < count:
            raise RuntimeError(f'Insufficient eligible {split} examples')
        with (output / f'{split}.jsonl').open('w') as f:
            for _, i in selected:
                f.write(json.dumps(rows[i]) + '\n')
        report[split] = {'total':len(rows), 'eligible':len(eligible),
                         'over_4096':oversized, 'no_target':empty,
                         'selected':len(selected), 'lengths':[n for n, _ in selected],
                         'source_indices':[i for _, i in selected]}
        print(json.dumps({split:report[split]}), flush=True)
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
