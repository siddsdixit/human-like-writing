# v3 Data Collection Plan

## Purpose

Build a durable, rights-aware corpus of high-quality human writing for the
fact-aligned AI-to-human rewrite dataset. The collection should represent
polished professional and long-form writing without relying on opaque web
scrapes or platform-restricted content.

## Collection Principle

Every document must have a durable source URL or source archive, a recorded
rights basis, acquisition timestamp, content hash, and removal path. Public
availability alone is not sufficient permission to use a text in model
training.

**Date cutoff:** accept human-source documents published on or before
**2021-12-31**. This limits post-ChatGPT contamination in the target side of
training pairs. A document with an unknown or unverifiable publication date is
rejected from the training corpus. It may be retained only in a separate,
clearly labelled discovery registry.

## Source Tiers

| Tier | Source class | Role in v3 | Collection method | Rights requirement |
| --- | --- | --- | --- | --- |
| A | Consented author corpus | Primary source for high-quality blog and professional voice | Author export or author-owned RSS/archive supplied with written permission | Explicit training permission and attribution/removal terms |
| B | Officially licensed editorial APIs | Polished reporting, essays, explainers, and opinion writing | Official API using its registered key and terms | API terms explicitly permit the intended training use |
| C | Public-domain or openly licensed archives | Broad, reproducible human-language baseline | Source dump or dataset release with per-record license metadata | Public domain or a license compatible with intended use |
| D | Research datasets with limited rights | Offline analysis or non-commercial research experiments only | Original dataset distribution | Written confirmation that the project use fits its license |

Tier A is the highest-value lane for the requested "top writer" quality.
Tier C supplies scale and reproducibility, but should not dominate the target
voice distribution.

## Substack and Medium

Substack and Medium are valuable **author-discovery and consent** channels,
not drop-in training datasets.

| Platform | What is available | Permitted corpus path |
| --- | --- | --- |
| Substack | Publications expose an RSS feed, but Substack's terms prohibit crawling, scraping, and storing significant portions of platform content. Its Developer API returns public profile/publication metadata, not a reusable article corpus. | Ask the writer for a source export or an author-owned canonical feed and collect only after signed permission. |
| Medium | User-generated text is owned by its author; Medium prohibits automated scraping. Its API requires authorization and does not grant a right to retain other authors' text for a corpus. | Obtain the author's export or explicit permission and, where applicable, use their authorized integration access. |

For both platforms, record the original platform URL as provenance, but store
the rights basis as the individual author's permission. Do not infer permission
from a public RSS feed, free post, platform popularity, or an AI-crawler
setting.

## LinkedIn Policy

Do not scrape, crawl, automate, or copy LinkedIn articles or posts. LinkedIn's
User Agreement prohibits software and other processes that scrape or copy the
service, including articles and profiles.

Use one of these collection paths instead:

1. An author supplies a LinkedIn data export or the original manuscript and
   signs the corpus permission form.
2. An author provides a canonical article URL from their own site, newsletter,
   or RSS feed, together with permission for that version.
3. A source is obtained through an official LinkedIn API under a written use
   agreement that expressly allows retention and model training.

The target corpus records the author as the source, rather than treating
LinkedIn as a source license.

## Initial Target Mix

Build a 6,000-document source corpus before AI-pair generation. This is the
source pool, not the final training-pair count.

| Segment | Target documents | Intended contribution |
| --- | ---: | --- |
| Consented professional-blog and newsletter writers | 2,500 | Strongest match for professional, opinionated, readable prose |
| Consented LinkedIn-origin writing via author export or canonical repost | 1,000 | Professional short and medium-form distribution |
| Licensed editorial API content | 1,000 | Edited explanatory and argumentative writing |
| Openly licensed / public-domain long-form prose | 1,000 | Sentence rhythm and narrative variety |
| Licensed expert community writing | 500 | Concrete, practical, explanatory voice |

No segment may exceed 45% of the accepted corpus. Maintain a separate
evaluation set of at least 150 documents with no authors, documents, or
near-duplicates shared with training.

## Author Selection Rubric

Add an author only after scoring the following from public metadata and a
manual sample. Store the evidence in the source registry.

| Criterion | Minimum standard |
| --- | --- |
| Body of work | At least 20 substantive, dateable long-form pieces or 50 shorter professional posts |
| Quality | Human editor review of a five-document sample: clear viewpoint, concrete details, varied syntax, and low boilerplate |
| Provenance | Canonical author or publisher URL and stable archive/export |
| Publication date | On or before 2021-12-31, verifiable from source metadata or a durable archive |
| Rights | Explicit permission or a documented compatible license for each included work |
| Diversity | No author contributes more than 5% of accepted documents; balance genres and domains |
| Safety | Exclude private correspondence, personal data beyond normal bylines, and material with unclear ownership |

Do not select writers solely because they are famous or highly followed. Their
body of work, consent, and the match to the target writing distribution matter
more than audience size.

## Source Registry Schema

Maintain `data/source_registry.jsonl`; one row per document. Do not store
source text until its row has passed rights validation.

```json
{
  "document_id": "author_slug-2026-0001",
  "author_id": "author_slug",
  "source_tier": "A",
  "canonical_url": "https://example.com/article",
  "title": "...",
  "published_at": "2021-06-12",
  "acquired_at": "2026-09-24T00:00:00Z",
  "acquisition_method": "author_export",
  "rights_basis": "signed_author_permission_v1",
  "rights_evidence_url": "https://...",
  "license": "custom-training-permission",
  "text_sha256": "...",
  "genre": "professional_essay",
  "word_count": 0,
  "quality_review": "accepted",
  "status": "accepted"
}
```

Keep author contact information in a separate restricted file. It must not be
included in training data, artifacts, logs, or commits.

## Quality and Rights Gates

1. **Rights gate:** verify the exact document's license or recorded permission.
2. **Date gate:** verify `published_at <= 2021-12-31`; reject missing or later
   dates from the training corpus.
3. **Provenance gate:** resolve the canonical URL or archive identifier and
   save the source snapshot/hash.
4. **Text gate:** remove boilerplate, navigation, duplicated reposts,
   transcripts, and low-content fragments.
5. **Quality gate:** run automated length/language/duplicate checks, then
   manually review five documents per new author or source.
6. **Split gate:** assign by author before pair generation. No author may
   appear in more than one of train, validation, or evaluation.
7. **Removal gate:** support removal by document or author ID, rebuild affected
   manifests, and retire derived pairs and adapters as required.

## Collection Work Packages

### WP1 — Build the source registry and consent packet

- Implement the registry schema and validation.
- Prepare a short author permission form that states training use, attribution
  preference, retention, withdrawal process, and whether redistribution is
  allowed.
- Create a removal ledger and dataset-version manifest.

**Exit:** ten sample records validate end-to-end without source text leakage
into the contact/permission records.

### WP2 — Acquire Tier C baseline sources

- Start with Common Pile components that retain usable license metadata.
- Add individually verified public-domain or openly licensed sources from
  Wikisource or Project Gutenberg, preserving the actual work's rights status.
- Prefer essays, speeches, correspondence, and nonfiction over fiction where
  the target is professional prose.

**Exit:** 1,000 accepted documents with per-document provenance and a sampled
rights audit of at least 5%.

### WP3 — Establish licensed editorial access

- Obtain a negotiated publisher agreement whose terms explicitly cover the
  planned generative-AI training use. A standard developer API key alone is
  insufficient for this purpose.
- Acquire only through the approved interface, capture its API/source
  identifier, and follow all display, attribution, retention, and usage
  restrictions.
- Do not treat access through Common Crawl as rights clearance for publisher
  content.

**Exit:** legal/terms review recorded; 1,000 documents accepted or this lane
is removed from the release scope.

### WP4 — Recruit the author corpus

- Create a candidate list across technology, business, science, design,
  operations, and personal-professional writing.
- Use Substack and Medium to identify high-quality writers, then contact the
  author or rights holder; do not automate post collection from either
  platform.
- Contact authors or rights holders with the permission packet.
- Ingest only author-provided exports or explicitly approved canonical feeds.
- Pilot with 20 authors and target 25–50 documents per author where available.

**Exit:** at least 500 accepted documents from at least 20 authors, with no
single author above 10% of the pilot.

### WP5 — Collect LinkedIn-origin material by permission

- Invite writers to provide their original drafts, LinkedIn data export, or
  canonical cross-posts.
- Record the author-provided provenance and permission, then normalize text
  while retaining quotes, dates, and other factual spans.
- Never use automated LinkedIn collection as a fallback.

**Exit:** 100 accepted documents from at least ten consenting authors.

### WP6 — Curate, version, and prepare for pair generation

- Run source-level deduplication, language checks, PII review, and genre/length
  balancing.
- Split by author, freeze `source_corpus_v1`, and publish its manifest and
  data card.
- Select only accepted training sources for fact-aligned AI-pair generation.

**Exit:** target mix achieved, split isolation passes, and the data card lists
every source class, license/permission basis, known limitation, and removal
procedure.

## Immediately Collectible Sources

The following can be gathered after adding the source-specific license check
and provenance fields above:

- Common Pile components with compatible per-record licensing metadata.
- Public-domain works selected individually from Project Gutenberg or
  Wikisource; verify each work instead of relying on the platform name.
- Guardian articles only after an API key is registered and its terms are
  recorded for the intended use.

Top-writer blogs and LinkedIn-origin writing require author rights clearance
before collection. This restriction preserves a corpus that can be audited and
used long-term.

## First Collection Milestone

Deliver `source_corpus_pilot_v1` with 1,100 documents:

- 800 Tier C open/public-domain, chosen to favor essays and nonfiction.
- 200 Tier A consented or openly licensed author-blog documents.
- 100 Tier A LinkedIn-origin documents supplied directly by consenting authors
  or from their approved canonical reposts.

Run the quality, rights, and duplicate audits; then review the style
distribution before scaling to the 6,000-document target.
