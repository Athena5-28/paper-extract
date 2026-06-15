"""Per-DOI orchestration + resumable batch (§2, §11, §16).

The pipeline is a mostly-stateless per-DOI chain, resumable from the ledger::

    resolve → fetch → normalise → extract → (validate) → corpus
                                      └────────────▶ undeposited (B/C) sub-pipeline (§9)

Two properties from the design drive the shape here:

* **Cache-as-raw, structures-as-derived** (§11): :func:`process_doi` is
  *cache-first at the raw layer* — if a DOI's raw blob is already in the fetch
  cache (§6), resolve+fetch are skipped entirely, so re-running after an
  extractor fix recomputes the whole corpus **from cache without re-fetching**
  and **without any network**.
* **Resumability** (§11): the ledger records each DOI's :class:`Status` /
  :class:`ErrorClass`; ``DONE`` DOIs are skipped, ``FAILED`` retried.

The network stages (``resolve`` / ``fetch``) and the live accession validators
are imported here at module top via their sibling modules; ``import litextract``
itself stays network-free because the package re-exports this module lazily.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .models import (
    DocFormat,
    ErrorClass,
    RawDocument,
    RouteKind,
    Section,
    SectionedDoc,
    Status,
    StructureEntity,
)

# --------------------------------------------------------------------------- #
# Result record
# --------------------------------------------------------------------------- #


@dataclass
class PipelineResult:
    """Outcome of processing one DOI (for batch summaries / tests)."""

    doi: str
    status: Status
    n_structures: int = 0
    n_data_refs: int = 0
    error: ErrorClass | None = None
    from_cache: bool = False
    crossref_link: tuple[str, str] | None = None  # (preprint_doi, published_doi) from §10
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Cache-first raw reconstruction (§6, §11)
# --------------------------------------------------------------------------- #


def _load_cached_raw(cfg: Config, doi: str) -> RawDocument | None:
    """Reconstruct a :class:`RawDocument` from the §6 fetch cache, or ``None``.

    This is the seam that makes offline recompute (§11) possible: a warm DOI is
    rebuilt from disk without resolve/fetch ever touching the network.
    """
    from .fetch import cache_key, read_cache  # network-stage module (lazy)

    result = read_cache(cfg.corpus_dir, cache_key(doi))
    if not result:
        return None
    content, meta = result
    if not content:
        return None
    meta = meta or {}
    fmt_val = meta.get("doc_format")
    fmt = (
        DocFormat(fmt_val)
        if fmt_val in DocFormat._value2member_map_
        else DocFormat.PDF
    )
    rk_val = meta.get("route_kind")
    route_kind = RouteKind(rk_val) if rk_val in RouteKind._value2member_map_ else None
    return RawDocument(
        doi=doi,
        content=content,
        doc_format=fmt,
        source_url=meta.get("source_url", ""),
        route_kind=route_kind,
        mimetype=meta.get("mimetype"),
    )


# --------------------------------------------------------------------------- #
# Live accession validation (§8) — polite, optional
# --------------------------------------------------------------------------- #


def _validate_entities(
    conn,
    cfg: Config,
    doi: str,
    entities: list[StructureEntity],
) -> None:
    """Existence-check each entity's accession and pull its canonical sequence (§8).

    A 404 records an ``ACCESSION_VALIDATION_FAILED`` anomaly (hallucination/typo,
    §8) but does **not** fail the paper — one bad accession shouldn't sink a DOI
    that has others. Politely throttled by ``cfg.min_interval_s`` per call.
    """
    from . import extract  # offline-core; validators do a lazy requests import
    from . import ledger

    for e in entities:
        if cfg.min_interval_s:
            time.sleep(cfg.min_interval_s)
        verdict = extract.validate_accession(e.accession, e.type, cfg=cfg)
        e.validated = verdict
        if verdict is False:
            ledger.add_anomaly(
                conn,
                doi,
                ErrorClass.ACCESSION_VALIDATION_FAILED.value,
                f"{e.type.value}:{e.accession} not found in source DB",
            )
        elif verdict is True and e.canonical_sequence is None:
            if cfg.min_interval_s:
                time.sleep(cfg.min_interval_s)
            seq = extract.fetch_canonical_sequence(e.accession, e.type, cfg=cfg)
            if seq:
                e.canonical_sequence = seq
        # Recompute the confidence now that validation is known (§14).
        extract.score_confidence(e)


# --------------------------------------------------------------------------- #
# Per-DOI processing
# --------------------------------------------------------------------------- #


def process_doi(
    conn,
    cfg: Config,
    doi: str,
    meta: dict | None = None,
    *,
    orchestrator=None,
    validate: bool = True,
    do_datarefs: bool = True,
    abstract_fallback: bool = True,
    use_llm: bool = False,
) -> PipelineResult:
    """Run one DOI through the chain, persisting to the corpus; never raises (§16).

    ``meta`` carries the embedder CSV row (``title`` / ``source`` / ``year`` /
    ``abstract``). Honors resumability: a ``DONE`` / ``SKIPPED_DUPLICATE`` DOI is
    left untouched. Cache-first: a warm raw blob skips resolve + fetch (offline
    recompute, §11). Set ``validate=False`` for a fully offline run.
    """
    from . import corpus as corpus_mod  # noqa: F401  (kept for symmetry / clarity)
    from . import ledger
    from . import corpus
    from . import normalise as normalise_mod
    from . import extract

    meta = meta or {}
    title = meta.get("title")
    notes: list[str] = []
    cr_link: tuple[str, str] | None = None  # authoritative preprint↔published (§10)

    # Register the paper's embedder metadata (§4) without touching ledger state.
    ledger.upsert_paper(
        conn, doi, title=title, source=meta.get("source"), year=meta.get("year")
    )

    # Resumability (§11): skip terminal states.
    if not ledger.should_process(conn, doi):
        status = ledger.get_status(conn, doi)
        return PipelineResult(doi=doi, status=status, notes=["skipped (already done)"])

    ledger.increment_attempts(conn, doi)

    try:
        # -- acquire raw bytes: cache-first, else resolve + fetch ------------- #
        raw = _load_cached_raw(cfg, doi)
        from_cache = raw is not None
        if raw is None:
            from . import resolve as resolve_mod

            rs = resolve_mod.resolve(doi, cfg)
            if rs.error is not None:
                ledger.record_error(conn, doi, rs.error, "; ".join(notes) or None)
                return PipelineResult(doi=doi, status=Status.FAILED, error=rs.error)
            if not rs.routes:
                err = ErrorClass.NO_OA_COPY
                ledger.record_error(conn, doi, err, "resolve produced no routes")
                return PipelineResult(doi=doi, status=Status.FAILED, error=err)
            ledger.set_status(conn, doi, Status.RESOLVED)

            # Capture the authoritative Crossref relation for batch dedup (§10).
            from . import dedup as _dedup

            def _canon(x: str) -> str:
                return _dedup.version_base(_dedup.normalise_doi(x))

            if rs.is_preprint_of:  # THIS doi is the preprint
                cr_link = (doi, _canon(rs.is_preprint_of))
            elif rs.has_preprint:  # THIS doi is the published version
                cr_link = (_canon(rs.has_preprint), doi)

            orch = orchestrator or _orchestrator(cfg)
            raw, fetch_notes = orch.fetch(rs)
            notes.extend(fetch_notes or [])
            if raw is None:
                # Optional low-priority fallback: extract from the abstract (§4/§5).
                if abstract_fallback and (meta.get("abstract") or _is_biorxiv(doi)):
                    return _process_from_abstract(
                        conn, cfg, doi, meta, validate=validate
                    )
                err = ErrorClass.FETCH_HTTP_ERROR
                ledger.record_error(conn, doi, err, "; ".join(notes) or None)
                return PipelineResult(
                    doi=doi, status=Status.FAILED, error=err, notes=notes
                )
        ledger.set_status(conn, doi, Status.FETCHED)

        # -- normalise ------------------------------------------------------- #
        try:
            doc = normalise_mod.normalise(
                raw, pdf_backend=cfg.pdf_backend, html_backend=cfg.html_backend,
                grobid_url=cfg.grobid_url,
            )
        except normalise_mod.NormaliseNeedsBackend as exc:
            # PDF/HTML with no Minerva backend (§7) — the common bioRxiv case
            # (a PDF was fetched but can't be parsed). Fall back to scanning the
            # embedder abstract so accessions named there (e.g. "deposited under
            # PDB 8ABC") are still recovered, instead of failing with nothing.
            if abstract_fallback and (meta.get("abstract") or _is_biorxiv(doi)):
                return _process_from_abstract(conn, cfg, doi, meta, validate=validate)
            err = ErrorClass.NORMALISE_MALFORMED
            ledger.record_error(conn, doi, err, f"needs backend: {exc}")
            return PipelineResult(doi=doi, status=Status.FAILED, error=err)

        if not doc.sections and not doc.title:
            if abstract_fallback and (meta.get("abstract") or _is_biorxiv(doi)):
                return _process_from_abstract(conn, cfg, doi, meta, validate=validate)
            err = ErrorClass.NORMALISE_MALFORMED
            ledger.record_error(conn, doi, err, "empty SectionedDoc")
            return PipelineResult(doi=doi, status=Status.FAILED, error=err)

        # Carry the embedder title if the document didn't supply one.
        if doc.title is None and title:
            doc.title = title

        # Surface which normaliser backend produced the doc (§7). When GROBID was
        # requested ('auto'/'grobid') but we fell back to the no-server text
        # backend, flag it so a run report shows the lower-fidelity parse instead
        # of silently degrading.
        if doc.backend_used:
            notes.append(f"backend={doc.backend_used}")
            if (cfg.pdf_backend or "").lower() in ("auto", "grobid") and (
                doc.backend_used == "text"
            ):
                ledger.add_anomaly(
                    conn, doi, "grobid_fallback",
                    "GROBID unreachable; parsed via the lower-fidelity text backend (§7)",
                )
        ledger.set_status(conn, doi, Status.NORMALISED)

        # -- extract --------------------------------------------------------- #
        strong, weak = extract.extract_accessions(doc, cue_window=cfg.cue_window)
        entities = extract.build_structure_entities(strong, doi, doc.title or title)
        for e in entities:
            extract.score_confidence(e)
        if validate and entities:
            _validate_entities(conn, cfg, doi, entities)
        if use_llm and entities:
            # Deferred LLM step (§8, §19): refine deposited-vs-cited. Degrades to
            # the regex role with no API key / SDK / on any error — never blocks.
            from . import classify as _classify

            _classify.classify_roles(entities, cfg, paper_title=doc.title or title)
        ledger.set_status(conn, doi, Status.EXTRACTED)

        # -- persist deposited structures (§3, §11) -------------------------- #
        corpus.upsert_structures(conn, entities, collection=cfg.collection)

        # -- undeposited (B/C) sub-pipeline (§9) ----------------------------- #
        n_refs = 0
        if do_datarefs:
            from .datarefs import run_datarefs

            # Discover data refs from STRONG (cue-gated) hits only — weak/uncued
            # tokens would seed noisy undeposited rows with no existence check (§9).
            refs = run_datarefs(doc, strong, cfg)
            if refs:
                corpus.upsert_data_references(conn, refs, collection=cfg.collection)
                n_refs = len(refs)

        # Coverage signal (§11): nothing found is an anomaly, not a hard error,
        # so the DOI still reaches DONE and stays out of the retry set.
        if not entities and n_refs == 0:
            ledger.add_anomaly(
                conn, doi, ErrorClass.NO_ACCESSIONS_FOUND.value,
                "no deposited accessions or undeposited data refs found",
            )

        ledger.set_status(conn, doi, Status.DONE)
        return PipelineResult(
            doi=doi,
            status=Status.DONE,
            n_structures=len(entities),
            n_data_refs=n_refs,
            from_cache=from_cache,
            crossref_link=cr_link,
            notes=notes,
        )

    except Exception as exc:  # the batch must survive one bad DOI (§16)
        ledger.record_error(conn, doi, ErrorClass.FETCH_HTTP_ERROR, f"pipeline: {exc!r}")
        return PipelineResult(doi=doi, status=Status.FAILED, error=ErrorClass.FETCH_HTTP_ERROR)


def _is_biorxiv(doi: str) -> bool:
    return doi.lower().startswith("10.1101/")


def _process_from_abstract(
    conn, cfg: Config, doi: str, meta: dict, *, validate: bool
) -> PipelineResult:
    """Low-priority fallback: extract from the abstract when full text is gone (§4/§5).

    Uses the embedder CSV abstract, or — for a bioRxiv DOI with no CSV abstract —
    the bioRxiv API abstract (enrichment). Hits land in an ``abstract`` section,
    which carries the lowest section weight in the confidence score (§14), so they
    never masquerade as strong evidence.
    """
    from . import ledger
    from . import corpus
    from . import extract

    abstract = meta.get("abstract") or ""
    if not abstract and _is_biorxiv(doi):
        from . import fetch as _fetch  # network stage (lazy)

        abstract = _fetch.biorxiv_abstract(doi, cfg) or ""
    if not abstract:
        # Nothing to scan — record the leak honestly instead of an empty DONE.
        ledger.record_error(conn, doi, ErrorClass.NORMALISE_MALFORMED, "no full text or abstract")
        return PipelineResult(doi=doi, status=Status.FAILED, error=ErrorClass.NORMALISE_MALFORMED)
    title = meta.get("title")
    doc = SectionedDoc(
        doi=doi,
        format=DocFormat.JATS_XML,
        title=title,
        sections=[Section(name="abstract", raw_title="Abstract", text=abstract)],
    )
    strong, weak = extract.extract_accessions(doc, cue_window=cfg.cue_window)
    entities = extract.build_structure_entities(strong, doi, title)
    for e in entities:
        extract.score_confidence(e)
    if validate and entities:
        _validate_entities(conn, cfg, doi, entities)
    corpus.upsert_structures(conn, entities, collection=cfg.collection)
    ledger.add_anomaly(
        conn, doi, "abstract_fallback",
        "full text unreachable; extracted from abstract only (low confidence)",
    )
    ledger.set_status(conn, doi, Status.DONE)
    return PipelineResult(
        doi=doi, status=Status.DONE, n_structures=len(entities),
        notes=["abstract fallback"],
    )


def _orchestrator(cfg: Config):
    """One shared :class:`FetchOrchestrator` (so the per-host rate limiter persists)."""
    from .fetch import FetchOrchestrator

    return FetchOrchestrator(cfg)


# --------------------------------------------------------------------------- #
# Batch (CSV → corpus → exports) (§4, §11, §13, §16)
# --------------------------------------------------------------------------- #


def read_embedder_csv(csv_path) -> list[dict]:
    """Read the embedder export (§4) into row dicts keyed by the contract columns.

    The sole data source: ``paper_id`` is the DOI; ``title`` is carried onto every
    output; ``abstract`` is the low-priority fallback. Other columns are retained
    verbatim. Uses pandas when available, else the stdlib ``csv`` reader.
    """
    try:
        import pandas as pd

        df = pd.read_csv(csv_path, dtype=str).fillna("")
        return df.to_dict(orient="records")
    except Exception:
        import csv as _csv

        with open(csv_path, newline="", encoding="utf-8") as fh:
            return list(_csv.DictReader(fh))


def _row_meta(row: dict) -> tuple[str, dict]:
    """Extract ``(doi, meta)`` from an embedder CSV row (§4).

    The DOI is canonicalised to its version base (§10): lowercased, scheme-stripped,
    and with a trailing bioRxiv ``vN`` removed — so ``…552285v1`` and ``…552285v2``
    collapse to ONE corpus key and the depositor-only merge unions them instead of
    double-counting every structure. Keeps the stored key consistent with the
    embedder's (version-less) ``paper_id`` for the §13 join.
    """
    from . import dedup

    raw = (row.get("paper_id") or row.get("doi") or "").strip()
    doi = dedup.version_base(dedup.normalise_doi(raw)) if raw else ""
    year = row.get("year")
    try:
        year = int(year) if year not in (None, "", "nan") else None
    except (TypeError, ValueError):
        year = None
    meta = {
        "title": (row.get("title") or "").strip() or None,
        "source": (row.get("source") or "").strip() or None,
        "year": year,
        "authors": (row.get("authors") or "").strip() or None,
        "abstract": (row.get("abstract") or "").strip() or None,
        "theme": (row.get("theme") or "").strip() or None,
    }
    return doi, meta


def run_batch(
    csv_path,
    cfg: Config,
    conn=None,
    *,
    limit: int | None = None,
    validate: bool = True,
    do_datarefs: bool = True,
    record_provenance: bool = True,
    progress=None,
    should_cancel=None,
    use_llm: bool = False,
) -> dict:
    """Process an embedder CSV end-to-end and write the corpus + CSV exports (§16).

    Returns the ledger :func:`run_report` dict, augmented with per-DOI results and
    the export paths. ``conn`` is opened from ``cfg`` if not supplied. Re-runs
    resume from the corpus (``DONE`` skipped, ``FAILED`` retried).

    ``progress`` is an optional callback ``(done, total, doi, result)`` invoked
    after each paper — the UI uses it to drive a live progress bar (§13).
    """
    from . import corpus
    from . import ledger

    owns_conn = conn is None
    if conn is None:
        conn = corpus.connect(cfg)
    cfg.ensure_dirs()

    rows = read_embedder_csv(csv_path)
    if limit is None:
        limit = cfg.limit
    if limit is not None:
        rows = rows[:limit]

    dois: list[str] = []
    pairs: list[tuple[str, dict]] = []
    for row in rows:
        doi, meta = _row_meta(row)
        if not doi:
            continue
        dois.append(doi)
        pairs.append((doi, meta))

    # Query provenance (§4, §11): record this CSV as a first-class query so
    # "what did this search contribute" stays answerable.
    if record_provenance and dois:
        qid = corpus.record_query(
            conn,
            query=str(Path(csv_path).name),
            source="embedder_csv",
            params={"limit": limit},
            collection=cfg.collection,
        )
        corpus.link_query_papers(conn, qid, dois)

    orch = _orchestrator(cfg)
    results: list[PipelineResult] = []
    total = len(pairs)
    cancelled = False
    for i, (doi, meta) in enumerate(pairs, 1):
        if should_cancel is not None and should_cancel():
            cancelled = True
            break  # stop early; what's been processed is already persisted
        res = process_doi(
            conn, cfg, doi, meta,
            orchestrator=orch,
            validate=validate,
            do_datarefs=do_datarefs,
            use_llm=use_llm,
        )
        results.append(res)
        if progress is not None:
            try:
                progress(i, total, doi, res)
            except Exception:
                pass

    # Collapse preprint↔published duplicates (§10): the same work under a bioRxiv
    # DOI and its published DOI would otherwise double-count its structures.
    # Authoritative Crossref relations (collected during resolve) are applied first;
    # the offline fuzzy match (title + author overlap, network-free → works from
    # cache) fills in the rest. Only pairs where BOTH DOIs were processed in this
    # batch are collapsed, so a searched preprint is never merged away into a
    # published DOI the user didn't search. (Version variants collapse at _row_meta.)
    merged_pairs: list[tuple[str, str]] = []
    if len(pairs) > 1:
        from . import dedup

        batch_dois = {d for d, _ in pairs}
        done_preprints: set[str] = set()

        def _collapse(preprint: str, published: str) -> None:
            if (preprint == published or preprint in done_preprints
                    or preprint not in batch_dois or published not in batch_dois):
                return
            if corpus.merge_paper(conn, preprint, published):
                ledger.set_status(conn, preprint, Status.SKIPPED_DUPLICATE)
                ledger.add_anomaly(
                    conn, preprint, "preprint_published_merge", f"merged into {published}"
                )
                merged_pairs.append((preprint, published))
                done_preprints.add(preprint)

        for r in results:  # authoritative Crossref relations first
            if r is not None and r.crossref_link:
                _collapse(*r.crossref_link)

        paper_rows = [
            {"doi": d, "title": m.get("title") or "", "authors": m.get("authors") or ""}
            for d, m in pairs
        ]
        for preprint_doi, published_doi in dedup.link_preprint_published(
            paper_rows, cfg.title_threshold, cfg.author_threshold
        ):
            _collapse(preprint_doi, published_doi)

    # Exports (§13): the two CSVs are derived artifacts, not the source of truth.
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    structures_csv = cfg.output_dir / "structures.csv"
    undeposited_csv = cfg.output_dir / "undeposited.csv"
    n_struct = corpus.export_structures_csv(conn, structures_csv, collection=cfg.collection)
    n_dataref = corpus.export_data_references_csv(
        conn, undeposited_csv, collection=cfg.collection
    )

    report = ledger.run_report(conn)
    report["results"] = [
        {
            "doi": r.doi,
            "status": r.status.value,
            "n_structures": r.n_structures,
            "n_data_refs": r.n_data_refs,
            "error": r.error.value if r.error else None,
            "from_cache": r.from_cache,
        }
        for r in results
    ]
    report["exports"] = {
        "structures_csv": str(structures_csv),
        "structures_rows": n_struct,
        "undeposited_csv": str(undeposited_csv),
        "undeposited_rows": n_dataref,
    }
    report["merged_preprints"] = [
        {"preprint": p, "published": q} for p, q in merged_pairs
    ]
    report["cancelled"] = cancelled
    # Visibility (§4/§5): how many papers were extracted from ABSTRACT ONLY because
    # full text was unreachable — so an "all done" run doesn't hide a 0%-full-text result.
    report["abstract_only_papers"] = sum(
        1 for a in report.get("anomalies", []) if a.get("kind") == "abstract_fallback"
    )

    if owns_conn:
        conn.close()
    return report
