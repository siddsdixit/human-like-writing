"""Strip newsletter/social boilerplate footers from article text before chunking.

Found in the 2026-10-01 data audit: 29% of the 7,933-article corpus ends in
boilerplate ("Subscribe", "Share", "Thanks for reading", bylines, etc.) that
the model otherwise learns to reproduce as part of "how human writing ends."

Strategy: trim trailing lines that match known footer/boilerplate patterns,
stopping at the first line (from the end) that looks like real prose. Never
touches the body -- only the tail, and only lines, never mid-sentence.
"""
import argparse
import json
import re
import sys
from pathlib import Path

FOOTER_LINE_RE = re.compile(
    r"^\s*("
    r"subscribe\b.*|share\b.*|share this post.*|share .*(thinking|newsletter|post)$|"
    r"thanks for reading.*|"
    r"leave a comment.*|comment below.*|sign up.*|follow me.*|"
    r"like this post.*|patreon.*|buy me a coffee.*|"
    r"if you (enjoyed|liked) this.*|"
    r"get \d+% off.*|\d+% off for.*|upgrade to paid.*|become a (paid )?subscriber.*|"
    r"originally published.*|this (post|article) (first appeared|was originally).*|"
    r"©.*|all rights reserved.*"
    r")\s*$",
    re.I,
)
# A bare "Subscribe" / "Share" button-label line (very short, no sentence punctuation)
BUTTON_LINE_RE = re.compile(r"^\s*(subscribe|share|sign up|follow|like|comment)s?\W*$", re.I)

# Sign-off paragraphs: a short closing line (often with a name) that contains a
# newsletter sign-off phrase anywhere in it, e.g. "Thanks for reading and have a
# great week,\n\nPacky" or "please subscribe here.\n\nBest,\n\nName".
SIGNOFF_PHRASE_RE = re.compile(
    r"(thanks for reading|please (subscribe|forward|share|spread the word)|"
    r"spread the word|sign up here|subscribe here|tell .*(friends|others)|"
    r"forward (this|away)|share (it|this) with|share this (link|newsletter|post)|"
    r"if you'?re (enjoying|finding this)|enjoy the rest of your)",
    re.I,
)
# A short trailing "name-only", "Best,\nName", or "cheers,\nName \u{emoji}" line
# (<=4 words plus optional trailing emoji/punctuation, no sentence punctuation)
SHORT_CLOSING_LINE_RE = re.compile(
    r"^\s*(P\.?S\.?.*|"
    r"[A-Za-z][\w'.-]*(\s+[A-Za-z][\w'.-]*){0,3}[,.]?\s*[\U0001F300-\U0001FAFF☀-➿]?\s*)$"
)


# Substack byline rendering artifact: "<Title>\n\n<Author Name><Mon DD, YYYY><N>Share\n\n<body>"
# -- author name, date, and share-count are smashed together with no spacing.
# Strip that whole byline line (keep the title line before it and the body after).
LEADING_BYLINE_RE = re.compile(
    r"^([A-Z][a-zA-Z.'-]+(?: [A-Z][a-zA-Z.'-]+){0,3})"
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2}, \d{4}"
    r"\d*\s*Share\s*$",
    re.M,
)


def strip_leading_byline(text: str) -> str:
    lines = text.split("\n")
    for i, line in enumerate(lines[:4]):  # byline only ever appears near the very top
        if LEADING_BYLINE_RE.match(line.strip()):
            del lines[i]
            # also drop one adjacent blank line so we don't leave a double gap
            if i < len(lines) and not lines[i].strip():
                del lines[i]
            return "\n".join(lines)
    return text


def strip_trailing_footer(text: str, max_lines_scanned: int = 8) -> str:
    text = strip_leading_byline(text)
    lines = text.split("\n")
    end = len(lines)
    scanned = 0
    while end > 0 and scanned < max_lines_scanned:
        line = lines[end - 1]
        if not line.strip():
            end -= 1
            continue
        if FOOTER_LINE_RE.match(line) or BUTTON_LINE_RE.match(line):
            end -= 1
            scanned += 1
            continue
        break

    # Second pass: trim a trailing sign-off paragraph (a short closing
    # paragraph, optionally followed by a bare name/"Best," line, that
    # contains a sign-off phrase anywhere in it rather than matching a
    # whole-line pattern).
    lines = lines[:end]
    while lines and scanned < max_lines_scanned:
        # drop trailing blank lines first
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            break
        last = lines[-1]
        if SIGNOFF_PHRASE_RE.search(last):
            lines.pop()
            scanned += 1
            continue
        # a short closing line (e.g. "Best," or a bare name) directly after
        # a sign-off paragraph we already removed -- only strip if the next
        # (now-last) line, once we peek, also looks like a sign-off
        if SHORT_CLOSING_LINE_RE.match(last) and len(last.split()) <= 4:
            # look back one more non-blank line for a sign-off phrase
            j = len(lines) - 2
            while j >= 0 and not lines[j].strip():
                j -= 1
            if j >= 0 and SIGNOFF_PHRASE_RE.search(lines[j]):
                lines.pop()
                scanned += 1
                continue
        break

    stripped = "\n".join(lines).rstrip()
    return stripped if stripped else text  # never return empty


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="infile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    n_changed = 0
    chars_removed = 0
    with args.infile.open(encoding="utf-8") as fin, args.out.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            original = record["text"]
            cleaned = strip_trailing_footer(original)
            if cleaned != original:
                n_changed += 1
                chars_removed += len(original) - len(cleaned)
            record["text"] = cleaned
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} articles, {n_changed} had footers stripped, "
          f"{chars_removed:,} chars removed total -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
