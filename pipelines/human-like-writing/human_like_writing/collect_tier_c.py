"""Collect a small, auditable Tier C public-domain prose corpus.

This collector uses Gutendex's public Project Gutenberg catalogue, then
downloads only individual English works marked public domain in the United
States.  A work is accepted only when the text's Project Gutenberg header
contains a release date no later than 2021-12-31.  The release date is the
dateable source edition; the public-domain flag is the rights gate.

It deliberately does not fetch content from author platforms or publisher
sites.  Each accepted document is a complete work rather than a scraped page.
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Iterator

try:
    import truststore
except ImportError:  # pragma: no cover - optional dependency for managed networks
    truststore = None
else:
    truststore.inject_into_ssl()

import requests

GUTENDEX_BOOKS_URL = "https://gutendex.com/books"
GUTENBERG_EBOOK_URL = "https://www.gutenberg.org/ebooks/{book_id}"
GUTENBERG_LICENSE_URL = "https://www.gutenberg.org/policy/license.html"
CUTOFF = dt.date(2021, 12, 31)
MIN_WORDS = 350
MAX_WORDS = 35_000
NONFICTION_TERMS = {
    "biography", "essays", "history", "philosophy", "politics", "science",
    "sermons", "speeches", "travel", "social", "education", "letters",
    "autobiography", "economics", "law", "religion", "criticism",
}
FICTION_TERMS = {"fiction", "short stories", "novel", "drama", "poetry"}
RELEASE_RE = re.compile(r"Release date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4})", re.I)
START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)


def normalize_text(text: str) -> str:
    """Normalize Unicode and line endings without changing prose wording."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip() + "\n"


def clean_gutenberg_text(text: str) -> str:
    """Remove Gutenberg's licence wrapper, retaining only the work text."""
    start = START_RE.search(text)
    if not start:
        raise ValueError("missing Project Gutenberg start marker")
    end = END_RE.search(text, start.end())
    if not end:
        raise ValueError("missing Project Gutenberg end marker")
    return normalize_text(text[start.end():end.start()])


def release_date(text: str) -> dt.date:
    match = RELEASE_RE.search(text[:12_000])
    if not match:
        raise ValueError("missing Project Gutenberg release date")
    return dt.datetime.strptime(match.group(1), "%B %d, %Y").date()


def text_url(book: dict) -> str | None:
    """Choose the UTF-8 plain-text download advertised by Gutendex."""
    formats = book.get("formats", {})
    preferred = [
        url for media_type, url in formats.items()
        if media_type.startswith("text/plain") and "utf-8" in media_type.lower()
    ]
    return preferred[0] if preferred else None


def is_candidate(book: dict) -> bool:
    subjects = " ".join(book.get("subjects", [])).lower()
    return (
        book.get("copyright") is False
        and "en" in book.get("languages", [])
        and any(term in subjects for term in NONFICTION_TERMS)
        and not any(term in subjects for term in FICTION_TERMS)
        and text_url(book) is not None
    )


def catalogue_pages(session: requests.Session, sleep: float) -> Iterator[dict]:
    """Yield public-domain English catalogue records, following catalogue links."""
    url = GUTENDEX_BOOKS_URL
    params = {"languages": "en", "copyright": "false"}
    while url:
        response = session.get(url, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        yield from payload.get("results", [])
        url = payload.get("next")
        params = None
        if url:
            time.sleep(sleep)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def author_id(authors: list[dict]) -> str:
    """Return a stable opaque grouping ID for all credited authors."""
    names = sorted(author.get("name", "Unknown").strip() or "Unknown" for author in authors)
    return "gutenberg-author-" + sha256("\x1f".join(names))[:16]


def validate_record(record: dict, text: str | None = None) -> None:
    required = {
        "document_id", "author_id", "source_tier", "canonical_url", "title",
        "published_at", "acquired_at", "acquisition_method", "rights_basis",
        "rights_evidence_url", "license", "text_sha256", "genre", "word_count",
        "quality_review", "status", "date_evidence",
    }
    missing = required - record.keys()
    if missing:
        raise ValueError(f"missing registry fields: {sorted(missing)}")
    if record["source_tier"] != "C" or record["status"] != "accepted":
        raise ValueError("record is not an accepted Tier C document")
    if record["license"] != "public-domain-us":
        raise ValueError("unsupported license")
    if dt.date.fromisoformat(record["published_at"]) > CUTOFF:
        raise ValueError("document is newer than the cutoff")
    if not record["rights_evidence_url"].startswith("https://www.gutenberg.org/"):
        raise ValueError("rights evidence is not a Gutenberg URL")
    if not isinstance(record["word_count"], int) or record["word_count"] < MIN_WORDS:
        raise ValueError("document is too short")
    if text is not None and record["text_sha256"] != sha256(normalize_text(text)):
        raise ValueError("text hash does not match")


def make_record(book: dict, text: str, released: dt.date, acquired_at: str) -> dict:
    authors = book.get("authors") or [{"name": "Unknown"}]
    author_name = authors[0].get("name", "Unknown")
    book_id = book["id"]
    clean = clean_gutenberg_text(text)
    record = {
        "document_id": f"gutenberg-{book_id}",
        "author_id": author_id(authors),
        "contributor_ids": [author_id(authors)],
        "source_tier": "C",
        "source_class": "project_gutenberg_public_domain",
        "canonical_url": GUTENBERG_EBOOK_URL.format(book_id=book_id),
        "source_download_url": text_url(book),
        "title": book.get("title", f"Project Gutenberg eBook {book_id}"),
        "author": author_name,
        "subjects": book.get("subjects", []),
        "published_at": released.isoformat(),
        "date_evidence": "Project Gutenberg release date of this source edition in the downloaded eBook header",
        "acquired_at": acquired_at,
        "acquisition_method": "gutendex_catalogue_and_project_gutenberg_text",
        "rights_basis": "Gutendex copyright=false; Project Gutenberg public-domain work",
        "rights_evidence_url": GUTENBERG_LICENSE_URL,
        "license": "public-domain-us",
        "text_sha256": sha256(clean),
        "genre": "nonfiction_or_essay",
        "word_count": len(clean.split()),
        "quality_review": "automated_subject_length_and_boilerplate_filter",
        "withdrawal_supported": True,
        "status": "accepted",
    }
    validate_record(record, clean)
    return record


def collect(limit: int, out_dir: Path, sleep: float = 0.25, session: requests.Session | None = None) -> tuple[list[dict], list[dict]]:
    """Collect up to ``limit`` validated works and return accepted/rejected logs."""
    session = session or requests.Session()
    documents = out_dir / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    accepted, rejected = [], []
    acquired_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    for book in catalogue_pages(session, sleep):
        if len(accepted) >= limit:
            break
        if not is_candidate(book):
            continue
        try:
            response = session.get(text_url(book), timeout=60)
            response.raise_for_status()
            source_text = response.text
            released = release_date(source_text)
            clean = clean_gutenberg_text(source_text)
            words = len(clean.split())
            if released > CUTOFF:
                raise ValueError("release date is after cutoff")
            if not MIN_WORDS <= words <= MAX_WORDS:
                raise ValueError(f"word count {words} is outside {MIN_WORDS}-{MAX_WORDS}")
            record = make_record(book, source_text, released, acquired_at)
            path = documents / f"{record['document_id']}.txt"
            path.write_text(clean, encoding="utf-8")
            accepted.append(record)
        except (requests.RequestException, ValueError) as exc:
            rejected.append({"gutenberg_id": book.get("id"), "reason": str(exc)})
        time.sleep(sleep)
    return accepted, rejected


def write_manifest(out_dir: Path, accepted: list[dict], rejected: list[dict]) -> None:
    registry = out_dir / "source_registry.jsonl"
    registry.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in accepted), encoding="utf-8")
    (out_dir / "rejected.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rejected), encoding="utf-8"
    )
    corpus_hash = sha256(registry.read_text(encoding="utf-8"))
    lines = [
        "# Tier C Source Corpus Pilot v1",
        "",
        "## Scope",
        "",
        "This reproducible pilot contains complete English Project Gutenberg works selected from Gutendex. "
        "It contains no material from LinkedIn, Substack, Medium, author sites, or publisher sites.",
        "",
        "## Acceptance gates",
        "",
        "- Tier C only: Gutendex `copyright=false`, recorded as `public-domain-us`.",
        "- English, nonfiction/essay-oriented subject metadata, and 350 to 35,000 normalized words.",
        "- Project Gutenberg release date present in the downloaded text header and no later than 2021-12-31.",
        "- Project Gutenberg wrapper and licence boilerplate removed; text is NFC-normalized with LF line endings.",
        "",
        "## Provenance and reproducibility",
        "",
        "- Source catalogue: `https://gutendex.com/books?languages=en&copyright=false`.",
        "- Each registry row carries the canonical ebook URL, download URL, rights evidence URL, release-date evidence, source metadata, acquisition time, word count, and SHA-256 of its normalized text.",
        "- Rerun: `python -m human_like_writing.collect_tier_c --out data/source_corpus_pilot_v1 --limit 150`.",
        "- Registry SHA-256: `" + corpus_hash + "`.",
        "",
        "## Counts",
        "",
        f"- Accepted documents: {len(accepted)}",
        f"- Rejected candidate downloads: {len(rejected)}",
        "",
        "## Limitations",
        "",
        "`published_at` is the verified Project Gutenberg release date of the source edition, not an asserted first-publication date of the historical work. "
        "The public-domain status is limited to the United States and must be rechecked before any distribution or use outside that scope.",
    ]
    (out_dir / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--sleep", type=float, default=0.25)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 300:
        parser.error("--limit must be between 1 and 300 for this pilot")
    accepted, rejected = collect(args.limit, args.out, args.sleep)
    write_manifest(args.out, accepted, rejected)
    print(f"accepted={len(accepted)} rejected={len(rejected)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
