"""Split long articles into paragraph-aligned chunks before aigenify.

Motivation: the full multi-source corpus (Substack/Medium/blog/LinkedIn,
~7,900 articles) runs far longer per-article than the original
`raw_filtered.jsonl` sample this pipeline was built against (median ~8,000
chars vs. a ~1,800-char runtime cutoff). Truncating each article to a fixed
length keeps only the opening and discards the majority of every long
piece's content (measured: ~62% of total corpus content lost at a
4,096-char cutoff, ~80% at 2,048). Chunking instead preserves the full
article across multiple sequential windows, each becoming its own
(topic, ai, human) training record downstream via `aigenify.py`.

Splits are paragraph-aligned (never mid-sentence/mid-paragraph): chunks
are built by greedily packing whole paragraphs (blank-line-separated) up
to --max-chars, so a paragraph is only itself split if it alone exceeds
--max-chars.

Output: {id, text} JSONL, same shape `aigenify.py` already expects --
runs on this file unmodified. Each chunk's `id` is
"<parent_id>__chunkNNNN" so results can be traced back to the source
article; a separate `--manifest` JSONL records {id, parent_id,
chunk_index, num_chunks} for that traceability without polluting the
`{id, text}` shape aigenify.py reads.
"""
import argparse
import json
import sys
from pathlib import Path


def split_paragraphs(text: str) -> list:
    paras = [p.strip() for p in text.split("\n\n")]
    return [p for p in paras if p]


def chunk_text(text: str, max_chars: int) -> list:
    paras = split_paragraphs(text)
    if not paras:
        return []

    chunks = []
    current = []
    current_len = 0

    def flush():
        if current:
            chunks.append("\n\n".join(current))

    for para in paras:
        # A single paragraph longer than max_chars gets its own chunk
        # (hard-split on whitespace, never mid-word) rather than blowing
        # up the running chunk it would otherwise be appended to.
        if len(para) > max_chars:
            flush()
            current, current_len = [], 0
            words = para.split(" ")
            piece, piece_len = [], 0
            for word in words:
                added = len(word) + (1 if piece else 0)
                if piece_len + added > max_chars and piece:
                    chunks.append(" ".join(piece))
                    piece, piece_len = [], 0
                    added = len(word)
                piece.append(word)
                piece_len += added
            if piece:
                chunks.append(" ".join(piece))
            continue

        added = len(para) + (2 if current else 0)
        if current_len + added > max_chars and current:
            flush()
            current, current_len = [], 0
            added = len(para)
        current.append(para)
        current_len += added

    flush()
    return chunks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="infile", type=Path, required=True,
                         help="JSONL with 'id' and 'text' fields")
    parser.add_argument("--out", type=Path, required=True,
                         help="Output JSONL of {id, text} chunk records")
    parser.add_argument("--manifest", type=Path,
                         help="Optional JSONL of {id, parent_id, chunk_index, num_chunks}")
    parser.add_argument("--max-chars", type=int, default=4096,
                         help="Max chars per chunk (default 4096, matches --max-seq-length 4096 training run)")
    parser.add_argument("--min-chars", type=int, default=200,
                         help="Drop trailing chunks shorter than this (usually a small leftover paragraph)")
    args = parser.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    n_articles = 0
    n_chunks = 0
    n_dropped_short = 0

    with args.infile.open(encoding="utf-8") as fin, \
         args.out.open("w", encoding="utf-8") as fout, \
         (args.manifest.open("w", encoding="utf-8") if args.manifest else _NullWriter()) as fmanifest:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            n_articles += 1
            pieces = chunk_text(record["text"], args.max_chars)

            kept = []
            for piece in pieces:
                if len(piece) < args.min_chars and kept:
                    n_dropped_short += 1
                    continue
                kept.append(piece)

            for i, piece in enumerate(kept):
                chunk_id = f"{record['id']}__chunk{i:04d}"
                fout.write(json.dumps({"id": chunk_id, "text": piece}, ensure_ascii=False) + "\n")
                if args.manifest:
                    fmanifest.write(json.dumps({
                        "id": chunk_id,
                        "parent_id": record["id"],
                        "chunk_index": i,
                        "num_chunks": len(kept),
                    }) + "\n")
                n_chunks += 1

    print(f"{n_articles} articles -> {n_chunks} chunks "
          f"({n_dropped_short} short trailing chunks dropped) -> {args.out}",
          file=sys.stderr)
    return 0


class _NullWriter:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def write(self, *_a, **_k):
        pass


if __name__ == "__main__":
    raise SystemExit(main())
