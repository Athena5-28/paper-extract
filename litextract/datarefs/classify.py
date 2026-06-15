"""Classify an undeposited datum and orchestrate the B/C sub-pipeline (§9).

Two surfaces:

* :func:`classify` — assign :class:`DataClass` (FASTA_SEQUENCE / PDB_CIF_COORDS /
  TABULAR / OTHER), confirm :class:`RefType`, and **stamp** ``paper_doi`` +
  ``paper_title`` + ``origin_section`` + ``retrieval`` on the record (§3, §9). It
  infers the class from the downloaded file's extension first, then from the
  parsed payload as a fallback, so it works whether or not the network was up.
* :func:`run_datarefs` — the full **discover → fetch → parse → classify** chain
  for one paper (§9), tolerant of per-ref network/parse failure: one dead link
  never sinks the rest. Sibling/stage modules are imported **lazily** so this
  module imports independently during the parallel build.

This module is offline-core: no network import at module top.
"""

from __future__ import annotations

from pathlib import Path

from litextract.models import (
    AccessionHit,
    DataClass,
    DataReference,
    RefType,
    SectionedDoc,
)

# Extension → DataClass (§9 taxonomy). Mirrors parse.py's dispatch groups.
_FASTA_EXTS = (".fasta", ".fa", ".faa", ".fna", ".fas", ".mfa")
_STRUCT_EXTS = (".cif", ".mmcif", ".pdb", ".ent")
_TABULAR_EXTS = (".xlsx", ".xlsm", ".csv", ".tsv")

# ref_type → its native DataClass when the file extension is uninformative.
_REFTYPE_DEFAULT_CLASS: dict[RefType, DataClass] = {
    RefType.PDB: DataClass.PDB_CIF_COORDS,
    RefType.EMDB: DataClass.OTHER,  # cryo-EM map metadata, not a 1-D sequence/coords
    RefType.ALPHAFOLD: DataClass.PDB_CIF_COORDS,
    RefType.UNIPROT: DataClass.FASTA_SEQUENCE,
    RefType.GENBANK: DataClass.FASTA_SEQUENCE,
    RefType.ENA: DataClass.FASTA_SEQUENCE,
}


def _class_from_path(path_str: str | None) -> DataClass | None:
    """Infer DataClass from a cached file's extension (§9).

    Uses :func:`parse.dispatch_ext` so a §6-cached ``<sha>.xlsx.bin`` resolves to
    ``.xlsx`` rather than the literal ``.bin`` cache suffix.
    """
    if not path_str:
        return None
    from .parse import dispatch_ext  # offline-core sibling; import lazily

    ext = dispatch_ext(Path(path_str))
    if ext in _FASTA_EXTS:
        return DataClass.FASTA_SEQUENCE
    if ext in _STRUCT_EXTS:
        return DataClass.PDB_CIF_COORDS
    if ext in _TABULAR_EXTS:
        return DataClass.TABULAR
    return None


def _class_from_payload(payload: str | None) -> DataClass | None:
    """Infer DataClass from the parsed payload when extension is unknown (§9)."""
    if not payload:
        return None
    text = payload.strip()
    # Notes (fetch/parse diagnostics) start with a bracket tag — not a payload.
    if text.startswith("["):
        return None
    low = text.lower()
    if low.startswith("structure ") or "chain(s)" in low:
        return DataClass.PDB_CIF_COORDS
    if low.startswith("sheet ") or low.startswith("delimited table"):
        return DataClass.TABULAR
    # A bare residue/nucleotide string (mostly letters) → a sequence.
    sample = text.replace("\n", "")[:200]
    if sample and sum(c.isalpha() for c in sample) >= 0.8 * len(sample):
        return DataClass.FASTA_SEQUENCE
    return None


def classify(
    ref: DataReference,
    paper_title: str | None = None,
    paper_doi: str | None = None,
) -> DataReference:
    """Assign ``data_class``, confirm ``ref_type``, and stamp provenance (§9, §3).

    ``paper_doi`` / ``paper_title`` arguments override only when the record's own
    fields are empty (discover already stamped them; these are a safety net for
    callers that classify a hand-built record). ``origin_section`` and
    ``retrieval`` are guaranteed non-empty afterwards (§9 requires the provenance).
    """
    # -- stamp the two tracking handles (§3): never blank them if already set --- #
    if not ref.paper_doi and paper_doi:
        ref.paper_doi = paper_doi
    if ref.paper_title is None and paper_title is not None:
        ref.paper_title = paper_title

    # -- guarantee provenance fields are populated (§9) ------------------------ #
    if not ref.origin_section:
        ref.origin_section = "other"
    if not ref.retrieval:
        ref.retrieval = "unknown"

    # -- confirm ref_type for supplement links by file type (§9) --------------- #
    # discover() emits supplement links provisionally as REPO_DOI; refine using
    # the downloaded extension so the taxonomy row is meaningful.
    inferred_path_class = _class_from_path(ref.file_path)
    if (
        ref.ref_type is RefType.REPO_DOI
        and ref.retrieval == "supplement link"
        and inferred_path_class is None
    ):
        # No parseable file recovered — leave ref_type as REPO_DOI (generic deposit).
        pass

    # -- assign data_class (§9): extension → payload → ref_type default → OTHER - #
    data_class = (
        inferred_path_class
        or _class_from_payload(ref.parsed_payload)
        or _REFTYPE_DEFAULT_CLASS.get(ref.ref_type)
        or DataClass.OTHER
    )
    ref.data_class = data_class
    return ref


def run_datarefs(
    doc: SectionedDoc,
    hits: list[AccessionHit],
    cfg: object,  # litextract.config.Config — loose to dodge an import cycle
) -> list[DataReference]:
    """Run the full B/C chain for one paper: discover → fetch → parse → classify (§9).

    Per-reference tolerant: a network failure leaves ``file_path=None`` and a note
    (fetch never raises), a parse failure leaves a note (parse never raises), and
    classify still assigns a ``data_class`` from the ref_type default. The whole
    function therefore returns a fully-stamped list even with no network.
    """
    # Lazy sibling-stage imports (parallel-build safe — never at module top).
    from .discover import discover
    from .fetch import fetch_dataref
    from .parse import parse_dataref

    candidates = discover(doc, hits, cfg)
    out: list[DataReference] = []
    for ref in candidates:
        try:
            ref = fetch_dataref(ref, cfg)
        except Exception as exc:  # belt-and-braces; fetch already guards internally
            if ref.parsed_payload:
                ref.parsed_payload += f"\n[run] fetch raised: {exc!r}"
            else:
                ref.parsed_payload = f"[run] fetch raised: {exc!r}"
        try:
            ref = parse_dataref(ref, cfg)
        except Exception as exc:
            if ref.parsed_payload:
                ref.parsed_payload += f"\n[run] parse raised: {exc!r}"
            else:
                ref.parsed_payload = f"[run] parse raised: {exc!r}"
        ref = classify(ref, paper_title=doc.title, paper_doi=doc.doi)
        out.append(ref)
    return out
