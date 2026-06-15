# litextract (Literature Data Extractor) — System Design

> **Naming:** this project is *litextract* in the repo. It is the **data-extraction half**
> of a wider literature pipeline whose **analysis half** is the *Literature Embedder*
> (referred to as *Atlas* in related work). The two are **separate programmes** that link
> through one CSV handoff and one shared corpus store; this document describes litextract only,
> and treats the embedder as an upstream **data source**, not a thing to modify. Unlike the
> embedder's doc, this is a **target design for a clean from-scratch build**, not an as-built
> record.

---

## 1. What it is

litextract turns a literature search into **structured structural-biology data**. It takes the
embedder's exported CSV of papers (one DOI per row), pulls each paper's full text, and extracts
two things: the **deposited** structures/sequences a paper contributes (PDB / UniProt / EMDB /
… accessions, validated against the source databases), and the **undeposited** data a paper
reports but never formally deposited (designed sequences, mutant constructs, computational
models) discovered through supplementary files and external repositories. Everything
accumulates into one DOI-keyed corpus that compounds across every search.

The embedder embeds **abstracts** to map themes; litextract fetches **full text** to extract
data. Same DOIs, different artifact, different job — they are deliberately separate systems
(§14) sharing only the CSV contract (§4) and the corpus store (§11).

The pipeline is a mostly-stateless per-DOI chain, resumable from a status ledger:

```
   embedder CSV ──▶ resolve ──▶ fetch ──▶ normalise ──▶ extract ──▶ dedup ──▶ corpus
   (paper_id=DOI)       │         │           │            │          │         │
                      routes   raw bytes  SectionedDoc  accessions  unique   structures
                              (JATS/PDF)                + B/C refs   entities + data_refs
                                                            │
                                                            ▼
                          ┌──────────── undeposited (B/C) sub-pipeline (§9) ─────────┐
                          │  discover ─▶ fetch ─▶ parse ─▶ classify                   │
                          │  JATS supp-links · repo DOIs (DataCite) · GitHub          │
                          │      → FASTA / .cif / .xlsx, typed + stamped with DOI+title │
                          └───────────────────────────────────────────────────────────┘
                                                            │
                                                            ▼
                     shared corpus  ◀── embedder writes papers / queries / map layout
                     (one DOI-keyed store; the two CSVs are exports; a Streamlit page reads it)
```

### Goals
- Extract **deposited** accessions for any DOI, validated by existence against RCSB / UniProt /
  EMDB — turning QC into a deterministic check, not a judgement call.
- Capture **undeposited** data (the B/C extension) at the **80/20 boundary**: structurally-tagged
  supplements + repository DOIs, parsing the clean formats only.
- Accept **any DOI**, not just bioRxiv — open-access first, publisher-paywalled deferred (§19).
- **Accumulate** into a persistent corpus so each search deepens a personal structural data lake,
  with every record traceable to its source DOI **and** title.
- Stay a **Streamlit-free library** that the embedder app gains a page for — testable from a REPL.

### Non-goals (deliberately out of scope — see §19)
- Re-fetching or re-deriving paper metadata: the embedder is the **sole** source of papers (§4).
- Paywalled / institutional publisher-TDM access (architecturally stubbed; deferred).
- Sequences locked in **supplementary PDFs** or **figures** (rung-3 / rung-4; deferred).
- The deposited-vs-cited **LLM classifier** (regex sets a first-pass role; LLM refines later).

---

## 2. Architecture at a glance

The code is a **Streamlit-free library** (`litextract/`); the only UI surface — the undeposited
page and the map cross-link — is added to the *Literature Embedder* app (§13), which owns all
Streamlit. The library never imports Streamlit, so every stage is independently testable from a
REPL or `pytest`. Network stages (`resolve`, `fetch`) import `requests`; the offline core
(`models`, `normalise`, `extract`, `dedup`, `ledger`, `corpus`) imports no network stack, so the
offline test surface needs no live APIs.

| Layer | Module(s) | Responsibility |
|---|---|---|
| **Data contract** | `models.py` | dataclasses + enums every layer speaks (network-free) |
| **Input** | `cli.py`, embedder CSV | DOIs + metadata from the embedder; the only data source |
| **Resolve** | `resolve.py` | DOI → source identity + ranked fetch routes (Crossref + Unpaywall + bioRxiv) |
| **Fetch** | `fetch.py` | route → raw bytes; pluggable fetchers, fallback chain, DOI-keyed cache |
| **Normalise** | `normalise.py` | raw → `SectionedDoc` (JATS; PDF/HTML defer to Minerva backends) |
| **Extract** | `extract.py` | regex-first accession extraction + cue-gating + live validation |
| **Undeposited (B/C)** | `datarefs/` | discover → fetch → parse → classify supplementary & repository data |
| **Dedup** | `dedup.py` | exact / version / preprint↔published linkage |
| **Corpus** | `corpus.py`, `ledger.py` | accumulating DOI-keyed store; status, errors, resumability |
| **Presentation** | embedder app | new Streamlit page (undeposited table) + map cross-link |

---

## 3. Data model (`litextract/models.py`)

Stdlib-only dataclasses and enums form the contract between stages, so any module imports them
without dragging in `requests`/`lxml`. The two output units are `StructureEntity` (deposited)
and `DataReference` (undeposited).

```python
class Status(Enum):   PENDING RESOLVED FETCHED NORMALISED EXTRACTED DONE FAILED SKIPPED_DUPLICATE
class ErrorClass(Enum):  RESOLUTION_FAILED NO_OA_COPY PAYWALL_NO_ACCESS FETCH_HTTP_ERROR
                         NORMALISE_MALFORMED NO_ACCESSIONS_FOUND ACCESSION_VALIDATION_FAILED
                         SEQUENCE_MISMATCH
class Role(Enum):        UNKNOWN DEPOSITED_CANDIDATE DEPOSITED CITED   # regex guesses; LLM refines
class RefType(Enum):     PDB UNIPROT EMDB ALPHAFOLD GENBANK ENA REPO_DOI GITHUB   # §9 taxonomy
class DataClass(Enum):   FASTA_SEQUENCE PDB_CIF_COORDS TABULAR OTHER              # the "type" classifier
class DocFormat(Enum):   JATS_XML PUBLISHER_XML HTML PDF

@dataclass
class SectionedDoc:                  # source-agnostic; every normaliser emits this
    doi: str; format: DocFormat; title: str | None
    sections: list[Section]          # Section(name, raw_title, text); name ∈ controlled vocab
    supplementary: list[SuppLink]    # <supplementary-material>/<media> xlink:href, for §9

@dataclass
class StructureEntity:               # OUTPUT A — one row per (deposited accession, depositing paper)
    accession: str; type: AccessionType; paper_doi: str; paper_title: str
    role: Role
    sections: list[str]; contexts: list[str]            # provenance: where + verbatim snippet
    organism: str | None; protein: str | None
    canonical_sequence: str | None; validated: bool | None
    confidence: float | None                            # §14; cue + section + validation + agreement
    cited_by: list[str]                                 # depositor-only: citers recorded, not new rows

@dataclass
class DataReference:                 # OUTPUT B — one row per undeposited datum (§9)
    paper_doi: str; paper_title: str                    # the two tracking handles, always set
    ref_type: RefType; data_class: DataClass
    accession_or_doi: str | None; source_url: str       # where it was retrieved from
    origin_section: str                                 # e.g. data_availability | methods | supplementary
    retrieval: str                                      # supplement link | DataCite manifest | GitHub path
    file_path: str | None; parsed_payload: str | None   # local cache path + normalised payload
    confidence: float | None
```

`paper_doi` is the universal key (it joins to the embedder's map and to the ledger).
`StructureEntity` follows a **depositor-only** policy: a paper that *deposits* an accession gets
a row; papers that merely *cite* it are recorded in `cited_by`, never as new rows (§10, §14).

---

## 4. Input contract (the *Literature Embedder* CSV)

litextract has exactly one data source: the embedder's export (`export.py::papers_dataframe`).
**This is assumed authoritative** — litextract never independently searches or re-fetches the
paper set. The columns, verbatim:

```
paper_id, source, title, authors, year, published, categories, theme, url, abstract
```

- **`paper_id` = the DOI** (bioRxiv DOI, or any publisher DOI once the corpus spans sources) and
  is the join key to the map and the corpus.
- `title` is carried straight onto every `StructureEntity`/`DataReference` for tracking (§3).
- `theme` (the embedder's HDBSCAN cluster label) is retained for the cross-link's cluster view.
- `abstract` is used only as a low-priority fallback section if full text is unreachable.

The embedder also owns the **query→paper provenance** (its search-history log, §10.5 of its doc);
litextract ingests that mapping into the shared corpus (§11) so "what did *this* search yield"
stays answerable. The CSV is the contract; nothing else crosses the boundary except the corpus.

---

## 5. Resolve (`resolve.py`)

A bare DOI says nothing about openness or format, so before fetching we ask three services and
emit a priority-ranked route list. This is the stage that makes **"any DOI"** tractable.

```python
resolve(doi: str, cfg: Config) -> ResolvedSource   # .publisher .is_oa .license .is_biorxiv
                                                    # .routes[] (priority-sorted) .is_preprint_of/.has_preprint
```

- **Crossref** (`api.crossref.org/works/{doi}`, `mailto=`) → publisher, license, text-mining
  full-text `link`s, and the `relation` (`is-preprint-of` / `has-preprint`) feeding dedup (§10).
- **Unpaywall** (`api.unpaywall.org/v2/{doi}?email=`) → `is_oa` + `best_oa_location` (PDF/landing).
- **bioRxiv detection** — the `10.1101/` prefix gets a direct-PDF backstop route.
- **Europe PMC** (`ebi.ac.uk/europepmc/.../fullTextXML`) is probed first: if it has the full text,
  that's the cleanest **JATS** route (clean sections + tables, no PDF parsing).

Routes are priority-sorted: **Europe PMC JATS (10)** < Unpaywall-OA-PDF (20) < Unpaywall-OA-HTML
(30) < Crossref-TDM (40) < bioRxiv-PDF (50). Closed-access with no OA copy is recorded as
`NO_OA_COPY` and skipped (publisher-TDM deferred; `cfg.allow_paywalled` is the future switch).

---

## 6. Fetch (`fetch.py`)

One interface, several impls, walked as a **fallback chain** in route-priority order. Every
success is cached on disk keyed by DOI — **the cache is also the test-fixture store** (a fetched
blob is a deterministic, offline, replayable input, so the suite never hammers live APIs).

```python
class BaseFetcher: fetch(doi, route) -> RawDocument
#   EuropePMCFetcher · UnpaywallOAFetcher · CrossrefTDMFetcher · BiorxivFetcher
class FetchOrchestrator: fetch(rs: ResolvedSource) -> (RawDocument | None, notes)   # cache-first
```

- **Cache:** `corpus/<sha1(doi)[:16]>.bin` + `.meta` (sha1 because DOIs contain `/`). Cache-first:
  a previously fetched DOI never touches the network.
- **Rate limiting:** a per-host minimum interval (`cfg.min_interval_s`, default 1 s) — these are
  free public services; there is no reason to be impolite for a one-off corpus run.
- **`BiorxivFetcher`** resolves the latest version via `api.biorxiv.org/details/biorxiv/{doi}`
  then pulls `biorxiv.org/content/{doi}v{ver}.full.pdf`.
- Retries/timeouts from `Config`; a route that yields nothing logs a note and the chain continues.

---

## 7. Normalise (`normalise.py`)

Raw bytes → a common `SectionedDoc`, so everything downstream is source-agnostic.

- **`JATSNormaliser`** (pure `lxml`, **offline-testable**) is the workhorse — Europe PMC and most
  PubMed-Central-mirrored OA articles are JATS. Namespace-stripped (`_localname`); pulls abstract
  + body `<sec>` paragraphs + `<table-wrap>` + `<fig>` as separate sections; maps headings onto a
  controlled vocab (`introduction|results|methods|discussion|data_availability|table|figure|other`);
  and extracts `<supplementary-material>`/`<media>` `xlink:href` into `SectionedDoc.supplementary`
  — the discovery surface for §9, with **zero scraping**.
- **`PDFNormaliser` / `HTMLNormaliser`** are interface-complete but **defer to backends on
  Minerva** (GROBID → TEI, or Docling → markdown). Without a backend they raise
  `NormaliseNeedsBackend` — clearly, not silently — kept out of the offline test surface so it has
  no heavy/native deps.
- **`normalise(raw, pdf_backend=…, html_backend=…)`** dispatches on `DocFormat`.

**Critical invariant:** text extraction recurses with **element separators**, never
`''.join(itertext())`. Adjacent table cells `<td>filament</td><td>8ABC</td>` must become
`filament 8ABC`, not `filament8ABC` — the latter hides `8ABC` from the `\b`-anchored regex (§8).
This is a preserved fix (§14).

---

## 8. Extraction (`extract.py`)

**Regex-first, by design:** accessions are highly regular strings, so a rules pass is cheaper and
more reliable than an LLM for *finding* them. The LLM's real job — deposited-vs-cited and
organism/protein linking — is deferred.

```python
extract_accessions(doc, require_cue=True) -> (hits: list[AccessionHit], weak: list[AccessionHit])
```

- **Patterns:** classic 4-char PDB (`\b[1-9][A-Za-z0-9]{3}\b`) and the official UniProtKB grammar.
  Extended types (EMDB / AlphaFold DB / GenBank / ENA) are added as typed patterns here and feed
  both deposited extraction and the §9 taxonomy.
- **Cue-gating** suppresses the obvious false positives (a bare token like a **year** also matches
  the PDB shape). A candidate is a **strong hit** only if a database cue is within a ±140-char
  window — `pdb|protein data bank|rcsb|pdbe|emdb|accession` for PDB, plus `uniprot|swiss-prot|…`
  for UniProt; **deposition language** (`deposit\w*|accession code|under accession`) *also*
  qualifies. No cue → held as a **weak candidate** for live-validation promotion, not trusted.
- **Provenance:** every hit carries its section + a verbatim context snippet.
- **Deposition heuristic:** deposition language near a hit pre-labels `role=DEPOSITED_CANDIDATE`;
  otherwise `UNKNOWN`. (The precise classifier is the deferred LLM step.)
- **Live validation** (existence check, lazy `requests` import so the module stays network-free):
  `validate_pdb` (`data.rcsb.org/.../entry/`), `validate_uniprot` (`rest.uniprot.org/.../{acc}.json`).
  A 404 → `ACCESSION_VALIDATION_FAILED` (hallucination/typo). `fetch_canonical_sequence` pulls the
  authoritative sequence (UniProt `.fasta` / PDBe molecules) — sequence-source **option (a)**, and
  the validation backbone for §9's parsed-vs-canonical work.

---

## 9. Undeposited data — the B/C sub-pipeline (`datarefs/`)

The reframe that defines scope: the **Data Availability Statement is a pointer-resolver, not a
data store**. Parsing it for accessions and fetching them is just §8 (option a). The B/C
sub-pipeline exists for **undeposited** data only — sequences/coordinates a paper reports but
never deposited (designed binders, mutant constructs, models) — which lives in **supplementary
files** and **external repositories**, not DAS prose. It mirrors the article pipeline but for
*data references*, and targets the **80/20 boundary**: structurally-tagged supplements + repository
DOIs, clean formats only.

**The effort gradient** (handle structure × payload readability): accessions (done, §8) →
**structured supplements + repository DOIs (this — the 20% effort that recovers ~80% of usable
undeposited data)** → PDF-supplement table parsing (rung 3, deferred) → figures (rung 4, out).
The dividing line is exactly the JATS-tagged / DataCite-resolvable boundary; cross it and you're
scraping and OCR-ing (§19).

Four stages:

- **`discover.py`** — emit `DataReference` *candidates* from three handles: (1) typed external
  accessions from §8; (2) `SectionedDoc.supplementary` links (JATS `xlink:href`, no scraping);
  (3) repository DOIs / GitHub URLs parsed from the data-availability section.
- **`fetch.py`** — resolve + download each. Accessions → DB fetch (EMDB / AlphaFold DB / GenBank
  fetchers alongside §8's). **Repository DOIs → one DataCite call** (`api.datacite.org`) → file
  manifest → download, so **no per-repository code** for Zenodo/Figshare/Dryad. **GitHub** is the
  one dedicated fetcher (design repos often have no DOI). Cached like §6.
- **`parse.py`** — by file type: **FASTA → Biopython `SeqIO`**; **`.pdb`/`.cif` → `gemmi`** (SEQRES
  → sequence; faster/better mmCIF than Biopython); **`.xlsx` → pandas/openpyxl** (mutant/construct
  tables). Supplementary-PDF sequence parsing is **deferred** (rung 3).
- **`classify.py`** — assign `data_class` (FASTA / PDB-CIF / tabular / other) and `ref_type`, and
  **stamp every record with source DOI + paper title + origin section + retrieval provenance**.

### Data-reference taxonomy
| `RefType` | Handle | Resolve / validate | Payload |
|---|---|---|---|
| `PDB` | 4-char ID | RCSB / PDBe | `.cif` coords, SEQRES |
| `UNIPROT` | UniProtKB grammar | UniProt REST | canonical FASTA |
| `EMDB` | `EMD-\d+` | EMDB API | cryo-EM map metadata (paired with PDB) |
| `ALPHAFOLD` | `AF-\w+-F\d+` | AlphaFold DB | predicted model `.cif` |
| `GENBANK` / `ENA` | accession grammars | NCBI / ENA | nucleotide FASTA |
| `REPO_DOI` | dataset DOI | **DataCite** → manifest | whatever the deposit holds |
| `GITHUB` | repo URL | GitHub API | repo file listing |

The **(c) payoff**, recorded as a feature not a QC failure: pairwise-align each parsed novel
sequence against its canonical parent (§8) — the mismatches *are* the mutation set, indels
included (`D10A/H840A relative to UniProt Q…`). That alignment core is reused by deferred backlog
items (see `litextract_future_phases.txt`).

---

## 10. Deduplication (`dedup.py`)

Two distinct axes, deliberately separated.

- **Duplicate records = the same paper.** Three levels: **exact DOI**; **version collapse**
  (`…552285v2` → base); **preprint↔published linkage** (Crossref `is-preprint-of`, authoritative;
  `difflib` title + author-overlap fuzzy match as the offline fallback,
  `title_threshold=0.90 author_threshold=0.30`). Without this, a bioRxiv preprint and its
  published version double-count every structure once the corpus spans sources.
- **Redundant entries = the same *structure* across papers.** Handled not here but by the
  **depositor-only** entity policy (§3): a citation never spawns a new row. Sequence-identity
  clustering for *non-redundant sets* is a deferred backlog item.

```python
dedup_exact(records) -> (kept, dropped)                 # exact + version
link_preprint_published(records, …) -> [(doi, doi)]     # offline fuzzy fallback
link_via_crossref(resolved) -> [(doi, doi)]             # authoritative
```

---

## 11. The accumulating corpus (`corpus.py` + `ledger.py`)

The shift from per-run output to a **persistent DOI-keyed store every search writes into** — the
seam that makes litextract compound, and the shared substrate the cross-link (§13) reads. One
SQLite file (or DuckDB for analytics); the two CSVs become **exports**, not the source of truth.

| Table | Owner | Holds |
|---|---|---|
| `papers` | embedder-populated | doi, title, source, year + ledger status/error/attempts |
| `queries` | embedder-populated | query text, source, run-at, params, **collection** |
| `query_papers` | embedder-populated | query↔doi provenance (many-to-many) |
| `structures` | litextract | persisted `StructureEntity` (§3) |
| `data_references` | litextract | persisted `DataReference` (§9) |
| `anomalies` | litextract | human-review flags, distinct from hard errors |

Three properties that matter:

- **Query as a first-class object** + `query_papers` → "what did *this* search contribute" stays
  separable from "the whole lake", and a paper found by five searches is **one row with five
  provenance links** (this is where §10's redundancy handling pays off).
- **Collections, not one pool** — a lightweight tag per query (default `global`) keeps distinct
  projects (e.g. T4P vs Cas9) from silting into each other's datasets without fragmenting the store.
- **Cache is the raw layer, structures the derived layer** — because raw docs persist (§6),
  improving the extractor (a new cue, a bug fix) lets you **recompute the whole corpus from cache
  without re-fetching**. Every past paper retroactively benefits from every future fix for the cost
  of a local reprocess. This split is the main argument for the design.

`ledger.py` is the status mechanism inside that store: per-DOI `Status`, `ErrorClass`, anomalies,
and one `run_report()` (counts by status/error + anomaly list). It is three features at once —
**resumability** (skip `DONE`, retry `FAILED`), **error reporting**, and **coverage report** —
so a 700-paper run aggregates by *where it leaked*, not as an undifferentiated pile.

---

## 12. *(reserved — folded into §11)*

The embedder's caching section has no direct litextract analog: there is no Streamlit memoisation
layer to specify (the library is Streamlit-free). The on-disk **fetch cache** is §6 and the
durable **corpus store** is §11; both are deliberately the only persistence. This section number
is kept so cross-references to the embedder's numbering don't silently drift.

---

## 13. Presentation — the Streamlit page & map cross-link

litextract's only UI lives **inside the embedder app** as a new page (Streamlit multipage), so the
split is clean: deposited structures and undeposited data each get their own **CSV** and the
undeposited set gets its own **page**, separate from the embedder's map.

- **Undeposited page** — a filterable table of `DataReference` rows, each showing source **DOI +
  title** (tracking), `ref_type`, `data_class`, origin section, and a link to where it was
  retrieved; download as `undeposited.csv`. Deposited `structures.csv` is offered alongside.
- **Map cross-link** — the join key is the **DOI**, so the two surfaces are joinable with zero new
  identifiers. **Map → data:** select a node / lasso a cluster → panel lists the structures +
  undeposited data from those papers. **Data → map:** click a row → the map flies to that paper's
  node in its cluster context. A richer overlay colours/sizes map nodes by **structural yield**
  (deposited / undeposited-only / none) and facet-filters by `data_class` — a structural-coverage
  heatmap over the semantic landscape.
- **Why it's cheap:** both pages read the **one shared corpus** (§11), so the cross-link is *two
  views over one dataset*, not two apps shuttling files; selection is just a shared DOI. The
  integration surface collapses to a per-paper join — `doi → {map: x,y,cluster,theme |
  litextract: structures, data_refs, confidence}` — that both pages render from. The embedder
  writes the map layout; litextract writes the extraction layer; neither owns the other.

Rendering reuses the embedder's conventions (§9 of its doc): **SVG `go.Scatter`** only (no WebGL),
plain-list `customdata` for click-to-inspect.

---

## 14. Key design decisions & rationale

- **Embedder is the sole data source** (§4): litextract never re-searches. Keeps the two
  programmes separate and the boundary a single CSV + the shared corpus.
- **Regex-first, validate-by-existence** (§8): accessions are regular strings; a live 404 is the
  ground-truth QC signal, so validation is deterministic, not semantic.
- **Depositor-only entity policy** (§3, §10): one canonical row per *deposited* structure; citers
  recorded in `cited_by`. The alternative ("paper×mention" — a row per paper×accession, citations
  included) inflates the table and conflates "made it" with "cited it"; rejected as the default.
- **B/C targets rung 2 only** (§9): structured supplements + DataCite/GitHub, clean formats. The
  effort-to-yield ratio inverts past the JATS-tagged / DataCite boundary.
- **JATS over PDF; PDF deferred to Minerva backends** (§7): clean sections + tables beat parsing,
  and the heavy/native PDF deps stay out of the offline test surface.
- **Accumulating corpus with cache-as-raw / structures-as-derived** (§11): the corpus is rebuildable
  from cache when the extractor improves — the property that makes iterative development cheap.
- **Confidence as a first-class field** (§3): cue strength + section weight (Methods/DAS high, intro
  low) + live-validated + regex/LLM agreement, collapsed to one score so the corpus is *filterable
  by trust* rather than eyeballed. The thing that makes it a dataset, not a pile.
- **Streamlit-free library** (§2): REPL- and `pytest`-testable; the UI page is the embedder's.
- **Test discipline:** every new bug becomes a **new fixture + a failing test that reproduces it,
  then the fix**; cache blobs drop straight into `tests/fixtures/` as golden inputs.

These were hardened by the test loop on the built core; **preserved fixes worth not regressing**:
recursive element-separated text extraction (table cells must not fuse — `8ABC` was invisible
inside `filament8ABC3.1`); deposition language counting as a cue (so `deposited as 8ABC` is a
strong hit); the deposit-cue **stem** regex (`deposit\w*`, since `\bdeposit\b` never matches
"deposited"); cue-gating that keeps a bare **year** out of strong hits; the lazy `requests` import
that keeps the offline surface network-free; and the depositor-only `cited_by` aggregation.

---

## 15. Performance & scale

| Stage | 100 DOIs | 700 DOIs (Pilin.csv) |
|---|---|---|
| Resolve (3 APIs, rate-limited) | ~3–6 min | ~25–40 min (cold; ~0 warm) |
| Fetch (JATS/PDF, cache-first) | ~2–5 min | ~15–35 min (cold; ~0 warm) |
| Normalise (JATS, lxml) | < 5 s | ~20–40 s |
| Extract (regex + cue-gating) | < 2 s | ~5–15 s |
| Validate (live, per unique accession) | network-bound | network-bound (cached in corpus) |
| B/C fetch+parse (when refs present) | file-size-bound | file-size-bound |

The dominating cost is **network politeness** (the 1 s/host floor), not compute — so the
**accumulating corpus is also the performance story**: a warm corpus makes re-runs near-instant,
and re-extraction after a code change runs entirely from cache. Hard ceiling: live validation and
fetch are bounded by the source APIs' tolerance, which the rate limiter respects deliberately.

---

## 16. Build order (milestones)

Sequenced for Claude Code; each milestone is independently testable.

1. **Contract + offline core** — `models.py`, `ledger.py`, `normalise.py` (JATS), `extract.py`,
   `dedup.py`, the `tests/` harness + `sample_jats.xml`. Acceptance: offline suite green.
2. **Acquisition** — `config.py`, `resolve.py`, `fetch.py`, `pipeline.py`, `cli.py`. Acceptance: a
   real slice of the CSV runs end-to-end on Minerva, writing `structures.csv` + `run_report.json`;
   each live failure becomes a new fixture + test.
3. **Corpus** — `corpus.py`: promote entities into the SQLite store; ingest embedder query→paper
   provenance; CSVs become exports. Acceptance: two searches accumulate, dedup globally, recompute
   from cache.
4. **Undeposited (B/C)** — `datarefs/{discover,fetch,parse,classify}.py` + the taxonomy fetchers.
   Acceptance: `undeposited.csv` populated for papers with structured supplements / repo DOIs.
5. **Presentation** — the embedder-app page + the map cross-link over the shared corpus.

Each milestone lands behind the same test discipline; deferred tiers (§19) sit behind clean
interfaces so later phases extend without rework.

---

## 17. Repository layout

```
litextract/
├── litextract/
│   ├── __init__.py
│   ├── config.py            # contact email, paths, rate limits, scope flags
│   ├── models.py            # dataclasses + enums (network-free contract)
│   ├── ledger.py            # SQLite status ledger (lives in the corpus store)
│   ├── corpus.py            # accumulating store: queries / structures / data_references
│   ├── resolve.py           # DOI → source identity + ranked fetch routes
│   ├── fetch.py             # pluggable fetchers + fallback chain + DOI-keyed cache
│   ├── normalise.py         # raw → SectionedDoc (JATS; PDF/HTML deferred to Minerva)
│   ├── extract.py           # regex-first accession extraction + live validation
│   ├── dedup.py             # exact / version / preprint↔published linkage
│   ├── pipeline.py          # per-DOI orchestration + batch (resumable)
│   ├── cli.py               # CSV in → structures.csv + undeposited.csv + run_report.json
│   └── datarefs/            # B/C undeposited-data sub-pipeline (§9)
│       ├── discover.py      # JATS supp-links + repo DOIs + GitHub + typed accessions
│       ├── fetch.py         # DataCite / GitHub / supplement fetch + cache
│       ├── parse.py         # FASTA (Biopython) / .cif (gemmi) / .xlsx (pandas)
│       └── classify.py      # data_class + ref_type + DOI/title/provenance stamping
├── tests/
│   ├── _runner.py           # stdlib runner (no pytest needed)
│   ├── test_offline.py      # normalise / extract / dedup / ledger (network-free)
│   └── fixtures/
│       └── sample_jats.xml  # golden JATS; new bug → new fixture here
├── requirements.txt
├── README.md
├── DESIGN.md                # this document
└── corpus/                  # runtime: fetch cache + SQLite store, gitignored
```

The Streamlit **page** (§13) is added to the *Literature Embedder* repo, not here — litextract
ships the library and the page's data; the embedder ships the UI.

---

## 18. Dependencies & environment

Python **3.13** (matches the embedder). Runtime: `requests`, `pandas`, `lxml`; B/C adds
`biopython` (FASTA), `gemmi` (mmCIF/PDB), `openpyxl` (xlsx). Live validation hits RCSB / UniProt /
EMDB / AlphaFold DB / DataCite / GitHub REST APIs. PDF/HTML normalisation needs a **GROBID** or
**Docling** backend on Minerva (set `PDFNormaliser.backend`); without it, PDF-only DOIs fail
explicitly. The deferred LLM classifier would use **`claude-opus-4-8`** via the `anthropic` SDK,
degrading to the regex role without a key. Tests run under `pytest` or the bundled stdlib runner
(no `pytest`/`rapidfuzz` required — `difflib` and `sqlite3` stand in).

### Run
```bash
pip install -r requirements.txt
python -m litextract.cli papers.csv --email you@exeter.ac.uk --output output --limit 25
pytest -q                 # or: python tests/_runner.py
```

`--email` is required (Crossref / Unpaywall / Europe PMC rate-limit anonymous traffic). Re-runs
resume from the corpus: `DONE` DOIs skip, `FAILED` retry.

---

## 19. Out of scope / explored & declined

- **Publisher-paywalled / institutional TDM** — sanctioned publisher Text-and-Data-Mining APIs
  only, gated on entitlements litextract doesn't yet have. Stubbed (`allow_paywalled` flag +
  `PublisherTDMFetcher` slot); no credential-sharing or scraping-behind-login, ever.
- **Supplementary-PDF sequence/table parsing (rung 3)** — line-wrapped or rasterized sequences,
  the GROBID/Docling problem made worse. The gateway dependency for the long tail of mutation
  extraction; deferred behind the §9 interface.
- **Figures as data (rung 4)** — data as pixels; OCR/image analysis, enormous cost, fragile yield.
  Out.
- **Deposited-vs-cited LLM classifier** — regex sets a first-pass `Role`; the precise classifier
  (and its "regex-vs-LLM agreement" input to the confidence score) is a later step.
- **Re-searching / re-deriving papers** — the embedder is authoritative (§4); litextract never
  duplicates its job.
- **The wider backlog** — SIFTS residue mapping, ML-ready export, the mutation-effect table,
  structure-vs-canonical characterisation, sequence-identity clustering, watch/digest mode, and the
  measurement-grab are deliberately held for later phases. See `litextract_future_phases.txt`,
  which tiers them by effort/yield and notes the shared alignment backbone and corpus dependency.
```
