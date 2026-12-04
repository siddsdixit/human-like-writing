import base64
import json
from pathlib import Path

from human_like_writing import collect_gitenberg_tier_c


def _metadata(**overrides):
    value = {
        "language": "en",
        "rights": "Public domain in the USA.",
        "gutenberg_issued": "2018-01-01",
        "gutenberg_bookshelf": ["Politics"],
        "subjects": ["Political science"],
        "creator": {"authors": [{"agent_name": "Author, A."}]},
        "identifiers": {"gutenberg": "1"},
    }
    value.update(overrides)
    return value


def test_candidate_requires_english_public_domain_pre_cutoff_nonfiction():
    assert collect_gitenberg_tier_c.candidate(_metadata())
    assert not collect_gitenberg_tier_c.candidate(_metadata(language="fr"))
    assert not collect_gitenberg_tier_c.candidate(_metadata(rights="Copyrighted."))
    assert not collect_gitenberg_tier_c.candidate(_metadata(gutenberg_issued="2022-01-01"))
    assert not collect_gitenberg_tier_c.candidate(_metadata(subjects=["Fiction"]))


def test_candidate_accepts_string_or_list_metadata_terms():
    assert collect_gitenberg_tier_c.candidate(
        _metadata(gutenberg_bookshelf="Politics", subjects=["Political science"])
    )


def test_text_from_contents_decodes_base64_and_normalizes():
    content = base64.b64encode(b"One\r\nTwo\r\n").decode("ascii")
    assert collect_gitenberg_tier_c.text_from_contents({"encoding": "base64", "content": content}) == "One\nTwo\n"


def test_clean_text_from_contents_removes_project_gutenberg_wrapper():
    raw = (
        b"Header\n*** START OF THIS PROJECT GUTENBERG EBOOK SAMPLE ***\n"
        b"Human prose.\n*** END OF THIS PROJECT GUTENBERG EBOOK SAMPLE ***\nFooter"
    )
    content = base64.b64encode(raw).decode("ascii")
    assert collect_gitenberg_tier_c.clean_text_from_contents({"encoding": "base64", "content": content}) == "Human prose.\n"


def test_gitenberg_yaml_metadata_is_parsed_without_custom_tag_failures():
    value = collect_gitenberg_tier_c.parse_metadata(
        "language: en\nsubjects:\n- !lcsh 'Political science'\n"
    )
    assert value == {"language": "en", "subjects": ["Political science"]}


def test_text_filename_prefers_the_gutenberg_id_file():
    files = [{"type": "file", "name": "book.txt"}, {"type": "file", "name": "61.txt"}]
    assert collect_gitenberg_tier_c.text_filename(files, "61") == "61.txt"


def test_author_id_is_stable_for_a_writer():
    assert collect_gitenberg_tier_c.author_id(_metadata()) == collect_gitenberg_tier_c.author_id(_metadata())


def test_load_rows_restores_checkpointed_records(tmp_path: Path):
    path = tmp_path / "source_registry.jsonl"
    path.write_text(json.dumps({"document_id": "gitenberg-1"}) + "\n", encoding="utf-8")
    assert collect_gitenberg_tier_c.load_rows(path) == [{"document_id": "gitenberg-1"}]
