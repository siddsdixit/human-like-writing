"""Collect a small, auditable public-domain prose pilot from GITenberg.

GITenberg mirrors Project Gutenberg books in public GitHub repositories. This
collector uses GitHub's authenticated ``gh api`` client, which is available in
the project environment, instead of scraping author platforms or publisher
sites. It accepts only English works marked ``Public domain in the USA.``, with
a GITenberg/Project Gutenberg issue date on or before 2021-12-31.
"""
import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

import yaml

from .collect_tier_c import CUTOFF, MAX_WORDS, MIN_WORDS, clean_gutenberg_text, normalize_text, sha256

ORG = "GITenberg"
RIGHTS = "Public domain in the USA."
NONFICTION_TERMS = {
    "biography", "essays", "history", "philosophy", "politics", "science",
    "sermons", "speeches", "travel", "social", "education", "letters",
    "autobiography", "economics", "law", "religion", "criticism",
}
EXCLUDED_TERMS = {"fiction", "short stories", "novel", "drama", "poetry"}


class GITenbergLoader(yaml.SafeLoader):
    """Safe YAML loader which treats GITenberg's vocabulary tags as strings."""


def _construct_unknown_tag(loader, node):
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_mapping(node)


GITenbergLoader.add_constructor(None, _construct_unknown_tag)


def parse_metadata(text: str) -> dict:
    value = yaml.load(text, Loader=GITenbergLoader)
    if not isinstance(value, dict):
        raise ValueError("metadata is not a mapping")
    return value


def gh_json(endpoint: str, timeout: float = 30):
    result = subprocess.run(
        ["gh", "api", endpoint], check=True, text=True, capture_output=True, timeout=timeout
    )
    return json.loads(result.stdout)


def candidate(metadata: dict) -> bool:
    def values(key: str) -> list[str]:
        value = metadata.get(key, [])
        return [value] if isinstance(value, str) else value

    terms = " ".join(values("gutenberg_bookshelf") + values("subjects")).lower()
    issued = metadata.get("gutenberg_issued")
    try:
        issued_date = dt.date.fromisoformat(issued)
    except (TypeError, ValueError):
        return False
    return (
        metadata.get("language") == "en"
        and metadata.get("rights") == RIGHTS
        and issued_date <= CUTOFF
        and any(term in terms for term in NONFICTION_TERMS)
        and not any(term in terms for term in EXCLUDED_TERMS)
    )


def author_id(metadata: dict) -> str:
    authors = metadata.get("creator", {}).get("authors", [])
    names = sorted(author.get("agent_name", "Unknown") for author in authors) or ["Unknown"]
    return "gitenberg-author-" + sha256("\x1f".join(names))[:16]


def text_filename(files: list[dict], gutenberg_id: str) -> str | None:
    preferred = f"{gutenberg_id}.txt"
    names = {entry["name"] for entry in files if entry.get("type") == "file"}
    if preferred in names:
        return preferred
    text_files = sorted(name for name in names if name.endswith(".txt"))
    return text_files[0] if text_files else None


def text_from_contents(data: dict) -> str:
    import base64

    if data.get("encoding") != "base64" or not data.get("content"):
        raise ValueError("GITenberg text content is unavailable")
    return normalize_text(base64.b64decode(data["content"]).decode("utf-8"))


def clean_text_from_contents(data: dict) -> str:
    """Decode a GITenberg text file and remove Project Gutenberg boilerplate."""
    return clean_gutenberg_text(text_from_contents(data))


def collect(
    limit: int, out_dir: Path, sleep: float = 0.1, request_timeout: float = 30
) -> tuple[list[dict], list[dict]]:
    documents = out_dir / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    accepted, rejected = load_rows(out_dir / "source_registry.jsonl"), load_rows(out_dir / "rejected.jsonl")
    seen = {row.get("source_repository", "").rsplit("/", 1)[-1] for row in accepted}
    page = 1
    acquired_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    while len(accepted) < limit:
        repos = gh_json(
            f"orgs/{ORG}/repos?per_page=100&page={page}&sort=updated&direction=desc", request_timeout
        )
        if not repos:
            break
        page += 1
        for repo in repos:
            if len(accepted) >= limit:
                break
            name = repo["name"]
            if name in seen:
                continue
            seen.add(name)
            try:
                metadata = gh_json(f"repos/{ORG}/{name}/contents/metadata.yaml", request_timeout)
                metadata = parse_metadata(text_from_contents(metadata))
                if not candidate(metadata):
                    continue
                gutenberg_id = str(metadata["identifiers"]["gutenberg"])
                files = gh_json(f"repos/{ORG}/{name}/contents", request_timeout)
                filename = text_filename(files, gutenberg_id)
                if not filename:
                    raise ValueError("no root text file")
                text = clean_text_from_contents(
                    gh_json(f"repos/{ORG}/{name}/contents/{filename}", request_timeout)
                )
                words = len(text.split())
                if not MIN_WORDS <= words <= MAX_WORDS:
                    raise ValueError(f"word count {words} is outside {MIN_WORDS}-{MAX_WORDS}")
                issued = metadata["gutenberg_issued"]
                record = {
                    "document_id": f"gitenberg-{gutenberg_id}",
                    "author_id": author_id(metadata),
                    "contributor_ids": [author_id(metadata)],
                    "source_tier": "C",
                    "source_class": "gitenberg_project_gutenberg_public_domain",
                    "canonical_url": metadata["url"].replace("http://", "https://"),
                    "source_repository": repo["html_url"],
                    "source_file": filename,
                    "title": metadata.get("title", name),
                    "author": "; ".join(a.get("agent_name", "Unknown") for a in metadata.get("creator", {}).get("authors", [])),
                    "published_at": issued,
                    "date_evidence": "GITenberg metadata.gutenberg_issued",
                    "acquired_at": acquired_at,
                    "acquisition_method": "github_gitenberg_api",
                    "rights_basis": "GITenberg metadata rights: Public domain in the USA.",
                    "rights_evidence_url": metadata["rights_url"],
                    "license": "public-domain-us",
                    "text_sha256": sha256(text),
                    "genre": "nonfiction_or_essay",
                    "word_count": words,
                    "quality_review": "automated_metadata_length_filter",
                    "withdrawal_supported": True,
                    "status": "accepted",
                }
                (documents / f"{record['document_id']}.txt").write_text(text, encoding="utf-8")
                accepted.append(record)
                write_outputs(out_dir, accepted, rejected)
            except (
                subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, KeyError,
                UnicodeDecodeError, json.JSONDecodeError,
            ) as exc:
                rejected.append({"repository": name, "reason": str(exc)})
                write_outputs(out_dir, accepted, rejected)
            time.sleep(sleep)
    return accepted, rejected


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_outputs(out_dir: Path, accepted: list[dict], rejected: list[dict]) -> None:
    registry = out_dir / "source_registry.jsonl"
    registry.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in accepted), encoding="utf-8")
    (out_dir / "rejected.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rejected), encoding="utf-8"
    )
    manifest = {
        "corpus_id": "source_corpus_pilot_v1_gitenberg",
        "source": "GITenberg Project Gutenberg public-domain repositories",
        "publication_cutoff": CUTOFF.isoformat(),
        "accepted_document_count": len(accepted),
        "rejected_candidate_count": len(rejected),
        "registry_sha256": sha256(registry.read_text(encoding="utf-8")),
        "collection_contract": "English, public-domain-US, nonfiction metadata, Gutenberg issue date at or before cutoff, 350-35000 words.",
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument("--request-timeout", type=float, default=30)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 300:
        parser.error("--limit must be between 1 and 300")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    accepted, rejected = collect(args.limit, args.out, args.sleep, args.request_timeout)
    write_outputs(args.out, accepted, rejected)
    print(f"accepted={len(accepted)} rejected={len(rejected)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
