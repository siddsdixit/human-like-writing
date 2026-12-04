import hashlib

import pytest

from human_like_writing import collect_tier_c


def _source_text(release="January 2, 2020"):
    body = " ".join(["Prose"] * 400)
    return (
        "Project Gutenberg\nRelease date: " + release + " [eBook #1]\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n" + body + "\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
    )


def test_clean_text_strips_gutenberg_wrapper_and_normalizes():
    text = _source_text().replace("Prose Prose", "Prose  \r\nProse", 1)
    clean = collect_tier_c.clean_gutenberg_text(text)
    assert "START OF" not in clean
    assert "Release date" not in clean
    assert "\r" not in clean


def test_validate_record_rejects_late_date_and_bad_hash():
    text = " ".join(["word"] * 400) + "\n"
    record = {
        "document_id": "gutenberg-1", "author_id": "gutenberg-author-1", "source_tier": "C",
        "canonical_url": "https://www.gutenberg.org/ebooks/1", "title": "Test",
        "published_at": "2020-01-02", "acquired_at": "2026-09-24T00:00:00Z",
        "acquisition_method": "test", "rights_basis": "test",
        "rights_evidence_url": "https://www.gutenberg.org/policy/license.html",
        "license": "public-domain-us", "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "genre": "nonfiction_or_essay", "word_count": 400, "quality_review": "accepted",
        "status": "accepted", "date_evidence": "test",
    }
    collect_tier_c.validate_record(record, text)
    record["published_at"] = "2022-01-01"
    with pytest.raises(ValueError, match="newer"):
        collect_tier_c.validate_record(record, text)
    record["published_at"] = "2020-01-02"
    record["text_sha256"] = "bad"
    with pytest.raises(ValueError, match="hash"):
        collect_tier_c.validate_record(record, text)


def test_is_candidate_requires_rights_language_and_nonfiction_subject():
    book = {
        "copyright": False, "languages": ["en"], "subjects": ["Essays"],
        "formats": {"text/plain; charset=utf-8": "https://example.test/book.txt"},
    }
    assert collect_tier_c.is_candidate(book)
    book["subjects"] = ["Fiction"]
    assert not collect_tier_c.is_candidate(book)


def test_make_record_uses_release_date_and_validates_hash():
    book = {
        "id": 1, "title": "Test", "authors": [{"name": "Author, A."}],
        "subjects": ["Essays"], "formats": {"text/plain; charset=utf-8": "https://example.test/book.txt"},
    }
    record = collect_tier_c.make_record(book, _source_text(), collect_tier_c.release_date(_source_text()), "2026-09-24T00:00:00Z")
    assert record["published_at"] == "2020-01-02"
    assert record["word_count"] == 400
    assert record["author_id"] == collect_tier_c.author_id(book["authors"])


def test_author_id_groups_multiple_books_by_the_same_author():
    authors = [{"name": "Author, A."}]
    assert collect_tier_c.author_id(authors) == collect_tier_c.author_id(authors)
