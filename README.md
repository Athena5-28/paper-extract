# litextract — Literature Data Extractor

Turn a literature search into **structured structural-biology data**. `litextract`
takes the *Literature Embedder*'s exported CSV of papers (one DOI per row), pulls
each paper's full text, and extracts two things:

- **Deposited** structures/sequences a paper contributes — PDB / UniProt / EMDB /
  AlphaFold / GenBank / ENA accessions, **validated by existence** against the
  source databases (a live 404 is the ground-truth QC signal, not a judgement call).
- **Undeposited** data a paper reports but never formally deposited (designed
  sequences, mutant constructs, computational models), discovered through
  supplementary files and external repositories (Zenodo/Figshare/Dryad via DataCite,
  GitHub).

Everything accumulates into one **DOI-keyed corpus** that compounds across every
search. See [DESIGN.md](DESIGN.md) for the full design (this README is the
operational summary; section references like §8 point into it).

This is a **Streamlit-free library** — `import litextract` pulls no network stack;
the UI surface is a page added to the embedder app (§13), out of scope for this repo.

## Install

```bash
pip install -r requirements.txt   # requests, lxml, pandas (+ biopython, gemmi, openpyxl for §9)
```

Python **3.13**. The undeposited-data deps (`biopython` / `gemmi` / `openpyxl`)
are imported lazily, so the core library works without them.

## Run

```bash
python -m litextract.cli papers.csv --email you@exeter.ac.uk --output output --limit 25
```

`--email` is **required** (Crossref / Unpaywall / Europe PMC rate-limit anonymous
traffic, §18). The input CSV is the embedder export with columns
`paper_id, source, title, authors, year, published, categories, theme, url, abstract`
(`paper_id` = the DOI, §4). Outputs land in `--output`:

- `structures.csv` — deposited accessions (OUTPUT A)
- `undeposited.csv` — undeposited data references (OUTPUT B)
- `run_report.json` — coverage/error report (counts by status & error, anomalies)

Re-runs **resume from the corpus**: `DONE` DOIs skip, `FAILED` retry. Because raw
docs persist in the fetch cache (§6), improving the extractor lets you **recompute
the whole corpus from cache without re-fetching** (§11) — every past paper
retroactively benefits from every future fix.

Useful flags: `--collection <tag>` (keep projects separate, §11),
`--no-validate` (skip live validation for a fully offline run),
`--no-datarefs` (skip the §9 sub-pipeline), `--allow-paywalled` (enable the stubbed
publisher-TDM route, §19), `--pdf-backend grobid|docling` (§7).

## Library use

```python
from litextract import Config, run_batch
cfg = Config(email="you@exeter.ac.uk", collection="Cas9")
report = run_batch("papers.csv", cfg, limit=25)
print(report["totals"], report["exports"])
```

Every stage is independently importable and testable from a REPL:

```python
from litextract import normalise, extract
doc = normalise.JATSNormaliser().normalise(raw_document)
strong, weak = extract.extract_accessions(doc)            # cue-gated accession hits
entities = extract.build_structure_entities(strong, doi, doc.title)
```

## Architecture (§2)

```
embedder CSV ──▶ resolve ──▶ fetch ──▶ normalise ──▶ extract ──▶ dedup ──▶ corpus
 (paper_id=DOI)    routes   raw bytes  SectionedDoc  accessions  unique   structures
                                            │                              + data_refs
                                            └────▶ undeposited (B/C) sub-pipeline (§9)
                                                   discover → fetch → parse → classify
```

| Module | Responsibility |
|---|---|
| `models.py` | stdlib-only dataclasses + enums — the network-free contract every layer speaks |
| `config.py` | contact email, paths, rate limits, scope flags |
| `resolve.py` | DOI → source identity + priority-ranked fetch routes (Crossref + Unpaywall + Europe PMC + bioRxiv) |
| `fetch.py` | route → raw bytes; pluggable fetchers, fallback chain, DOI-keyed cache (cache-first) |
| `normalise.py` | raw → `SectionedDoc` (JATS via `lxml`; PDF/HTML defer to Minerva backends) |
| `extract.py` | regex-first accession extraction + cue-gating + live existence validation |
| `datarefs/` | undeposited (B/C) sub-pipeline: discover → fetch → parse → classify |
| `dedup.py` | exact / version / preprint↔published linkage |
| `corpus.py` + `ledger.py` | accumulating DOI-keyed SQLite store; status, errors, resumability |
| `pipeline.py` | per-DOI orchestration + resumable batch (cache-first for offline recompute) |
| `cli.py` | CSV in → `structures.csv` + `undeposited.csv` + `run_report.json` |

**Offline core** (`models`, `normalise`, `extract`, `dedup`, `ledger`, `corpus`)
imports no network stack — any live call uses a lazy `import requests` inside the
function. The two **network stages** (`resolve`, `fetch`) import `requests` at top.

## Tests

```bash
python tests/_runner.py     # bundled stdlib runner — no pytest needed
pytest -q                   # equivalent, if pytest is installed
```

The offline suite is network-free by construction: it drives `normalise` / `extract`
/ `dedup` / `ledger` / `corpus` directly, and runs an **end-to-end pipeline test**
by seeding the fetch cache with a golden JATS fixture — exercising
fetch-cache → normalise → extract → corpus → export and the §11 recompute-from-cache
idempotency, all without a single live request. Every new bug becomes a new fixture
+ a failing test that reproduces it, then the fix (§14).

## What's built vs. deferred

**Built** (Milestones 1–4, §16): the full offline core; the network acquisition
stages; the accumulating corpus with query→paper provenance and collections; the
undeposited (B/C) sub-pipeline at the rung-2 boundary (structured supplements +
DataCite/GitHub, clean FASTA/.cif/.xlsx formats).

**Deferred** (§19): the embedder Streamlit page + map cross-link (Milestone 5, lives
in the embedder repo); PDF/HTML normalisation backends (GROBID/Docling on Minerva);
supplementary-PDF and figure parsing (rungs 3–4); the deposited-vs-cited LLM
classifier (regex sets a first-pass `Role`, the LLM refines later — `claude-opus-4-8`
via the `anthropic` SDK, degrading to the regex role without a key). These sit
behind clean interfaces so later phases extend without rework.
