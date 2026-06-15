"""The accumulating DOI-keyed corpus store (§11).

One stdlib ``sqlite3`` file at ``cfg.db_path`` is the source of truth; the two
CSVs (``structures.csv`` / ``undeposited.csv``) are *exports*, not the store
(§11). This module owns the embedder-populated ``queries`` / ``query_papers``
tables and litextract's derived ``structures`` / ``data_references`` tables;
the ``papers`` / ``anomalies`` ledger tables belong to :mod:`ledger`, which is
imported **lazily** inside :func:`init_corpus` so each module stays independently
importable during the parallel build.

The merge is **depositor-only** (§3, §10): re-promoting the same
``(accession, paper_doi)`` unions provenance (sections / contexts / cited_by)
and keeps the best confidence/role/validation/sequence rather than spawning a
new row. ``json`` serialises the list/dict columns. Network-free.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from typing import TYPE_CHECKING

from .models import (
    AccessionType,
    DataClass,
    DataReference,
    RefType,
    Role,
    StructureEntity,
)

if TYPE_CHECKING:  # avoid a hard import cycle / keep config import cheap
    from .config import Config

# --------------------------------------------------------------------------- #
# Schema (§11) — pinned exactly; CREATE TABLE IF NOT EXISTS.
# --------------------------------------------------------------------------- #

_SCHEMA = """
CREATE TABLE IF NOT EXISTS queries(
    query_id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    source TEXT,
    run_at TEXT,
    params TEXT,
    collection TEXT DEFAULT 'global'
);

CREATE TABLE IF NOT EXISTS query_papers(
    query_id INTEGER NOT NULL,
    doi TEXT NOT NULL,
    PRIMARY KEY(query_id, doi)
);

CREATE TABLE IF NOT EXISTS structures(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    accession TEXT NOT NULL,
    type TEXT NOT NULL,
    paper_doi TEXT NOT NULL,
    paper_title TEXT,
    role TEXT,
    sections TEXT,
    contexts TEXT,
    organism TEXT,
    protein TEXT,
    canonical_sequence TEXT,
    validated INTEGER,
    confidence REAL,
    cited_by TEXT,
    collection TEXT DEFAULT 'global',
    UNIQUE(accession, paper_doi)
);

CREATE TABLE IF NOT EXISTS data_references(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_doi TEXT NOT NULL,
    paper_title TEXT,
    ref_type TEXT NOT NULL,
    data_class TEXT NOT NULL,
    accession_or_doi TEXT,
    source_url TEXT,
    origin_section TEXT,
    retrieval TEXT,
    file_path TEXT,
    parsed_payload TEXT,
    confidence REAL,
    collection TEXT DEFAULT 'global',
    UNIQUE(paper_doi, ref_type, accession_or_doi, source_url)
);

-- Indexes for DOI-/collection-scoped reads (§13 join) and the upsert SELECTs.
-- structures' UNIQUE is (accession, paper_doi) so a paper_doi-only lookup needs
-- its own index; data_references' UNIQUE already leads with paper_doi.
CREATE INDEX IF NOT EXISTS idx_structures_doi ON structures(paper_doi);
CREATE INDEX IF NOT EXISTS idx_structures_collection ON structures(collection);
CREATE INDEX IF NOT EXISTS idx_datarefs_collection ON data_references(collection);
CREATE INDEX IF NOT EXISTS idx_query_papers_doi ON query_papers(doi);
"""


def init_corpus(conn: sqlite3.Connection) -> None:
    """Create the four corpus tables and the ledger tables (§11).

    Imports :mod:`ledger` lazily so corpus.py stays importable on its own.
    """
    from . import ledger  # lazy sibling import (parallel-build rule)

    conn.executescript(_SCHEMA)
    ledger.init_ledger(conn)
    conn.commit()


# Must match Config.db_path — the single shared corpus DB filename (§11).
CORPUS_DB_FILENAME = "litextract.sqlite"


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    """Concurrency-friendly pragmas for the SHARED corpus (§11).

    WAL lets a reader (the embedder page) and a writer (an Extract run / CLI)
    work the one file without blocking each other; busy_timeout makes a brief
    write-lock wait-and-retry instead of raising 'database is locked' immediately.
    """
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")  # 30s
        conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:
        pass  # pragmas are best-effort (e.g. a read-only / unusual filesystem)


def connect(cfg: Config) -> sqlite3.Connection:
    """Open (creating dirs + schema) the single corpus DB for ``cfg`` (§11)."""
    cfg.ensure_dirs()
    conn = sqlite3.connect(str(cfg.db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    _apply_pragmas(conn)
    init_corpus(conn)
    return conn


def open_corpus(corpus_dir) -> sqlite3.Connection:
    """Open the shared corpus DB by folder, no :class:`Config`/email needed (§11, §13).

    The read-only seam for the embedder's Streamlit page: it only needs the
    DOI-keyed store, not a full run config. Creates the dir + schema if absent so
    a first-time viewer doesn't error.
    """
    from pathlib import Path

    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(corpus_dir / CORPUS_DB_FILENAME), timeout=30.0)
    conn.row_factory = sqlite3.Row
    _apply_pragmas(conn)
    init_corpus(conn)
    return conn


# --------------------------------------------------------------------------- #
# JSON list/dict (de)serialisation helpers
# --------------------------------------------------------------------------- #


def _dump_list(value: list[str] | None) -> str:
    """Serialise a list column to JSON (NULL becomes ``[]``)."""
    return json.dumps(list(value) if value else [])


def _load_list(blob: str | None) -> list[str]:
    """Parse a JSON list column back to a Python list (tolerant of NULL/junk)."""
    if not blob:
        return []
    try:
        data = json.loads(blob)
    except (ValueError, TypeError):
        return []
    return list(data) if isinstance(data, list) else []


def _union(existing: list[str], incoming: list[str]) -> list[str]:
    """Order-preserving set union — provenance accumulates, never duplicates."""
    seen: dict[str, None] = {}
    for item in (*existing, *incoming):
        if item not in seen:
            seen[item] = None
    return list(seen)


def _better_confidence(old: float | None, new: float | None) -> float | None:
    """Keep the higher confidence, treating None as the floor (§14)."""
    if old is None:
        return new
    if new is None:
        return old
    return max(old, new)


# Role precedence for the depositor-only merge: a firmer claim wins (§3, §10).
_ROLE_RANK: dict[Role, int] = {
    Role.UNKNOWN: 0,
    Role.CITED: 1,
    Role.DEPOSITED_CANDIDATE: 2,
    Role.DEPOSITED: 3,
}


def _better_role(old: str | None, new: str | None) -> str | None:
    """Keep the stronger role string by :data:`_ROLE_RANK`."""
    if old is None:
        return new
    if new is None:
        return old
    old_rank = _ROLE_RANK.get(Role(old), 0) if old in Role._value2member_map_ else -1
    new_rank = _ROLE_RANK.get(Role(new), 0) if new in Role._value2member_map_ else -1
    return new if new_rank > old_rank else old


# --------------------------------------------------------------------------- #
# structures — DEPOSITOR-ONLY upsert/merge (§3, §10)
# --------------------------------------------------------------------------- #


def upsert_structures(
    conn: sqlite3.Connection,
    entities: list[StructureEntity],
    collection: str = "global",
) -> None:
    """Persist/merge deposited structures, one row per ``(accession, doi)`` (§3).

    Depositor-only merge on ``UNIQUE(accession, paper_doi)``: re-promoting the
    same pair **unions** sections / contexts / cited_by and keeps the best
    confidence/role/validated/sequence — a citation never spawns a new row (§10).
    """
    for e in entities:
        type_value = e.type.value if isinstance(e.type, AccessionType) else str(e.type)
        role_value = e.role.value if isinstance(e.role, Role) else (
            str(e.role) if e.role is not None else None
        )
        validated_int = None if e.validated is None else int(bool(e.validated))

        existing = conn.execute(
            "SELECT * FROM structures WHERE accession = ? AND paper_doi = ?",
            (e.accession, e.paper_doi),
        ).fetchone()

        if existing is None:
            conn.execute(
                """
                INSERT INTO structures(
                    accession, type, paper_doi, paper_title, role,
                    sections, contexts, organism, protein, canonical_sequence,
                    validated, confidence, cited_by, collection)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    e.accession,
                    type_value,
                    e.paper_doi,
                    e.paper_title,
                    role_value,
                    _dump_list(e.sections),
                    _dump_list(e.contexts),
                    e.organism,
                    e.protein,
                    e.canonical_sequence,
                    validated_int,
                    e.confidence,
                    _dump_list(e.cited_by),
                    collection,
                ),
            )
            continue

        # -- merge into the existing depositor row (§10) -------------------- #
        merged_sections = _union(_load_list(existing["sections"]), e.sections or [])
        merged_contexts = _union(_load_list(existing["contexts"]), e.contexts or [])
        merged_cited_by = _union(_load_list(existing["cited_by"]), e.cited_by or [])
        merged_confidence = _better_confidence(existing["confidence"], e.confidence)
        merged_role = _better_role(existing["role"], role_value)
        # validated: True (1) wins over None/0; keep whichever is "more validated".
        old_val = existing["validated"]
        merged_validated = old_val
        if validated_int is not None and (old_val is None or validated_int > old_val):
            merged_validated = validated_int
        # sequence/title/organism/protein: fill blanks, keep existing otherwise.
        merged_seq = existing["canonical_sequence"] or e.canonical_sequence
        merged_title = existing["paper_title"] or e.paper_title
        merged_organism = existing["organism"] or e.organism
        merged_protein = existing["protein"] or e.protein

        conn.execute(
            """
            UPDATE structures SET
                paper_title = ?, role = ?, sections = ?, contexts = ?,
                organism = ?, protein = ?, canonical_sequence = ?,
                validated = ?, confidence = ?, cited_by = ?
            WHERE accession = ? AND paper_doi = ?
            """,
            (
                merged_title,
                merged_role,
                _dump_list(merged_sections),
                _dump_list(merged_contexts),
                merged_organism,
                merged_protein,
                merged_seq,
                merged_validated,
                merged_confidence,
                _dump_list(merged_cited_by),
                e.accession,
                e.paper_doi,
            ),
        )
    conn.commit()


# --------------------------------------------------------------------------- #
# data_references — undeposited data (§9)
# --------------------------------------------------------------------------- #


def upsert_data_references(
    conn: sqlite3.Connection,
    refs: list[DataReference],
    collection: str = "global",
) -> None:
    """Persist undeposited data refs, deduped on the natural key (§9, §11).

    Natural key (paper_doi, ref_type, accession_or_doi, source_url): a
    re-promotion refreshes the payload/path/confidence rather than duplicating
    the row. The match is done with an explicit ``IS``-comparing SELECT rather
    than ``ON CONFLICT`` because SQLite treats ``NULL`` as **distinct** in a
    UNIQUE constraint — and ``accession_or_doi`` is normally NULL for GitHub
    repos and bare supplement links (§9). Without this, the §11 "recompute the
    corpus from cache" property would duplicate those rows on every reprocess.
    """
    for r in refs:
        ref_type_value = r.ref_type.value if isinstance(r.ref_type, RefType) else str(
            r.ref_type
        )
        data_class_value = r.data_class.value if isinstance(
            r.data_class, DataClass
        ) else str(r.data_class)

        existing = conn.execute(
            """
            SELECT id, paper_title, origin_section, retrieval, file_path,
                   parsed_payload, confidence
            FROM data_references
            WHERE paper_doi = ?
              AND ref_type = ?
              AND accession_or_doi IS ?
              AND source_url IS ?
            """,
            (r.paper_doi, ref_type_value, r.accession_or_doi, r.source_url),
        ).fetchone()

        if existing is None:
            conn.execute(
                """
                INSERT INTO data_references(
                    paper_doi, paper_title, ref_type, data_class, accession_or_doi,
                    source_url, origin_section, retrieval, file_path, parsed_payload,
                    confidence, collection)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r.paper_doi,
                    r.paper_title,
                    ref_type_value,
                    data_class_value,
                    r.accession_or_doi,
                    r.source_url,
                    r.origin_section,
                    r.retrieval,
                    r.file_path,
                    r.parsed_payload,
                    r.confidence,
                    collection,
                ),
            )
            continue

        # Refresh the existing row: newer payload/path/confidence fill blanks;
        # data_class + collection are taken from the re-promotion.
        conn.execute(
            """
            UPDATE data_references SET
                paper_title = COALESCE(?, paper_title),
                data_class = ?,
                origin_section = COALESCE(?, origin_section),
                retrieval = COALESCE(?, retrieval),
                file_path = COALESCE(?, file_path),
                parsed_payload = COALESCE(?, parsed_payload),
                confidence = COALESCE(?, confidence),
                collection = ?
            WHERE id = ?
            """,
            (
                r.paper_title,
                data_class_value,
                r.origin_section,
                r.retrieval,
                r.file_path,
                r.parsed_payload,
                r.confidence,
                collection,
                existing["id"],
            ),
        )
    conn.commit()


# --------------------------------------------------------------------------- #
# queries + query_papers — embedder-populated provenance (§4, §11)
# --------------------------------------------------------------------------- #


def record_query(
    conn: sqlite3.Connection,
    query: str,
    source: str | None = None,
    run_at: str | None = None,
    params: dict | str | None = None,
    collection: str = "global",
) -> int:
    """Insert a query as a first-class object and return its ``query_id`` (§11)."""
    if params is not None and not isinstance(params, str):
        params = json.dumps(params)
    cur = conn.execute(
        """
        INSERT INTO queries(query, source, run_at, params, collection)
        VALUES(?, ?, ?, ?, ?)
        """,
        (query, source, run_at, params, collection),
    )
    conn.commit()
    return int(cur.lastrowid)


def link_query_papers(
    conn: sqlite3.Connection,
    query_id: int,
    dois: list[str],
) -> None:
    """Link a query to its papers (many-to-many provenance) (§11).

    A paper found by five searches is one structures row with five links here.
    """
    conn.executemany(
        "INSERT OR IGNORE INTO query_papers(query_id, doi) VALUES(?, ?)",
        [(query_id, doi) for doi in dois],
    )
    conn.commit()


# --------------------------------------------------------------------------- #
# Loaders — rows → contract dataclasses
# --------------------------------------------------------------------------- #


def _row_to_structure(row: sqlite3.Row) -> StructureEntity:
    validated = row["validated"]
    return StructureEntity(
        accession=row["accession"],
        type=AccessionType(row["type"]),
        paper_doi=row["paper_doi"],
        paper_title=row["paper_title"],
        role=Role(row["role"]) if row["role"] else Role.UNKNOWN,
        sections=_load_list(row["sections"]),
        contexts=_load_list(row["contexts"]),
        organism=row["organism"],
        protein=row["protein"],
        canonical_sequence=row["canonical_sequence"],
        validated=None if validated is None else bool(validated),
        confidence=row["confidence"],
        cited_by=_load_list(row["cited_by"]),
    )


def _row_to_data_reference(row: sqlite3.Row) -> DataReference:
    return DataReference(
        paper_doi=row["paper_doi"],
        paper_title=row["paper_title"],
        ref_type=RefType(row["ref_type"]),
        data_class=DataClass(row["data_class"]),
        accession_or_doi=row["accession_or_doi"],
        source_url=row["source_url"] or "",
        origin_section=row["origin_section"] or "",
        retrieval=row["retrieval"] or "",
        file_path=row["file_path"],
        parsed_payload=row["parsed_payload"],
        confidence=row["confidence"],
    )


def load_structures(
    conn: sqlite3.Connection,
    collection: str | None = None,
    dois=None,
) -> list[StructureEntity]:
    """Load deposited structures, optionally scoped to one ``collection`` (§11).

    ``dois`` (an iterable) further restricts to those paper DOIs — the DOI join
    the embedder page uses to show only the current search's papers (§13).
    """
    if collection is None:
        rows = conn.execute("SELECT * FROM structures ORDER BY id").fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM structures WHERE collection = ? ORDER BY id",
            (collection,),
        ).fetchall()
    entities = [_row_to_structure(r) for r in rows]
    if dois is not None:
        keep = set(dois)
        entities = [e for e in entities if e.paper_doi in keep]
    return entities


def merge_paper(conn: sqlite3.Connection, from_doi: str, to_doi: str) -> int:
    """Re-key ``from_doi``'s structures + data refs onto ``to_doi`` (§10).

    The preprint↔published collapse: the same work under two DOIs would otherwise
    double-count every structure. Re-keys via the depositor-only merge (so shared
    accessions union rather than duplicate) and deletes the now-empty source rows.
    Returns the number of source structure rows moved. No-op if the DOIs are equal.
    """
    if not from_doi or not to_doi or from_doi == to_doi:
        return 0
    moved = [s for s in load_structures(conn) if s.paper_doi == from_doi]
    for s in moved:
        s.paper_doi = to_doi
        # The published DOI is the depositor; remember the preprint as a citer link.
        if from_doi not in s.cited_by:
            s.cited_by = [*s.cited_by, from_doi]
    if moved:
        upsert_structures(conn, moved)  # merges into to_doi's rows
    moved_refs = [r for r in load_data_references(conn) if r.paper_doi == from_doi]
    for r in moved_refs:
        r.paper_doi = to_doi
    if moved_refs:
        upsert_data_references(conn, moved_refs)
    conn.execute("DELETE FROM structures WHERE paper_doi = ?", (from_doi,))
    conn.execute("DELETE FROM data_references WHERE paper_doi = ?", (from_doi,))
    conn.commit()
    return len(moved)


def load_data_references(
    conn: sqlite3.Connection,
    collection: str | None = None,
    dois=None,
) -> list[DataReference]:
    """Load undeposited data refs, optionally scoped to one ``collection`` (§11).

    ``dois`` restricts to those paper DOIs (the §13 cross-link join key).
    """
    if collection is None:
        rows = conn.execute("SELECT * FROM data_references ORDER BY id").fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM data_references WHERE collection = ? ORDER BY id",
            (collection,),
        ).fetchall()
    refs = [_row_to_data_reference(r) for r in rows]
    if dois is not None:
        keep = set(dois)
        refs = [r for r in refs if r.paper_doi in keep]
    return refs


# --------------------------------------------------------------------------- #
# CSV exports — the two output artifacts (§13)
# --------------------------------------------------------------------------- #

_STRUCTURE_COLUMNS = (
    "accession",
    "type",
    "paper_doi",
    "paper_title",
    "role",
    "sections",
    "contexts",
    "organism",
    "protein",
    "canonical_sequence",
    "validated",
    "confidence",
    "cited_by",
)

_DATAREF_COLUMNS = (
    "paper_doi",
    "paper_title",
    "ref_type",
    "data_class",
    "accession_or_doi",
    "source_url",
    "origin_section",
    "retrieval",
    "file_path",
    "parsed_payload",
    "confidence",
)


def _join_list(value: list[str]) -> str:
    """Serialise a list field for CSV as a ';'-joined string (§13)."""
    return ";".join(value)


def export_structures_csv(
    conn: sqlite3.Connection,
    path,
    collection: str | None = None,
) -> int:
    """Write ``structures.csv`` (OUTPUT A); return the row count (§13)."""
    entities = load_structures(conn, collection)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(_STRUCTURE_COLUMNS)
        for e in entities:
            writer.writerow(
                [
                    e.accession,
                    e.type.value if isinstance(e.type, AccessionType) else e.type,
                    e.paper_doi,
                    e.paper_title or "",
                    e.role.value if isinstance(e.role, Role) else (e.role or ""),
                    _join_list(e.sections),
                    _join_list(e.contexts),
                    e.organism or "",
                    e.protein or "",
                    e.canonical_sequence or "",
                    "" if e.validated is None else int(e.validated),
                    "" if e.confidence is None else e.confidence,
                    _join_list(e.cited_by),
                ]
            )
    return len(entities)


def export_data_references_csv(
    conn: sqlite3.Connection,
    path,
    collection: str | None = None,
) -> int:
    """Write ``undeposited.csv`` (OUTPUT B); return the row count (§13)."""
    refs = load_data_references(conn, collection)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(_DATAREF_COLUMNS)
        for r in refs:
            writer.writerow(
                [
                    r.paper_doi,
                    r.paper_title or "",
                    r.ref_type.value if isinstance(r.ref_type, RefType) else r.ref_type,
                    r.data_class.value
                    if isinstance(r.data_class, DataClass)
                    else r.data_class,
                    r.accession_or_doi or "",
                    r.source_url,
                    r.origin_section,
                    r.retrieval,
                    r.file_path or "",
                    r.parsed_payload or "",
                    "" if r.confidence is None else r.confidence,
                ]
            )
    return len(refs)


# --------------------------------------------------------------------------- #
# Cross-DOI non-redundant accession sets (§5 step 5; T2.3 seam)
# --------------------------------------------------------------------------- #
# The depositor-only store keeps one row per (accession, paper_doi). The same
# accession appearing in several papers is therefore several rows — redundant on
# the cross-DOI axis the per-paper merge intentionally does NOT touch. This
# collapses those into ONE non-redundant entry per distinct accession, recording
# every contributing paper, the depositor(s) vs citer(s), the type, the canonical
# sequence, and aggregate validated/confidence.
#
# Scope honesty (§5): this is *accession-level* non-redundancy — exact identity
# by accession id, plus an optional grouping of DISTINCT accessions that carry an
# identical ``canonical_sequence`` (the ``sequence_group`` field). True sequence-
# IDENTITY clustering at a similarity threshold (near-duplicate, not byte-equal)
# is the deferred backlog item T2.3 and needs an external aligner (e.g. mmseqs2),
# which is not a dependency here. ``sequence_group`` is the clean seam where a
# threshold clusterer would later replace exact-equality.

# Roles that mark a paper as a DEPOSITOR of an accession (vs a mere citer).
_DEPOSITOR_ROLES = frozenset({Role.DEPOSITED.value, Role.DEPOSITED_CANDIDATE.value})


def _aggregate_validated(values: list) -> bool | None:
    """Any True → True; else any False → False; else None (unknown)."""
    if any(v is True for v in values):
        return True
    if any(v is False for v in values):
        return False
    return None


def nonredundant_accession_sets(
    conn: sqlite3.Connection,
    collection: str | None = None,
) -> list[dict]:
    """Collapse structures across DOIs into non-redundant accession sets (§5).

    Returns one dict per distinct ``(type, accession)``, sorted by descending
    paper count then accession::

        {accession, type, n_papers, papers[], depositors[], citers[],
         validated: bool|None, best_confidence: float|None,
         canonical_sequence: str|None, sequence_group: str|None}

    ``sequence_group`` ties together distinct accessions that share an identical
    canonical sequence (the mmseqs2/T2.3 seam); ``None`` when an accession's
    sequence is unique or absent.
    """
    entities = load_structures(conn, collection)

    groups: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for e in entities:
        type_value = e.type.value if isinstance(e.type, AccessionType) else str(e.type)
        role_value = e.role.value if isinstance(e.role, Role) else (
            str(e.role) if e.role is not None else None
        )
        key = (type_value, e.accession)
        g = groups.get(key)
        if g is None:
            g = {
                "accession": e.accession,
                "type": type_value,
                "papers": [],
                "depositors": [],
                "citers": [],
                "_validated": [],
                "_confidences": [],
                "canonical_sequence": None,
            }
            groups[key] = g
            order.append(key)
        if e.paper_doi not in g["papers"]:
            g["papers"].append(e.paper_doi)
        bucket = "depositors" if role_value in _DEPOSITOR_ROLES else "citers"
        if e.paper_doi not in g[bucket]:
            g[bucket].append(e.paper_doi)
        g["_validated"].append(e.validated)
        if e.confidence is not None:
            g["_confidences"].append(e.confidence)
        if not g["canonical_sequence"] and e.canonical_sequence:
            g["canonical_sequence"] = e.canonical_sequence

    # Sequence-equality grouping: distinct accessions sharing one identical
    # canonical sequence get a shared group id (the representative accession).
    seq_to_accs: dict[str, list[str]] = {}
    for key in order:
        g = groups[key]
        seq = g["canonical_sequence"]
        if seq:
            seq_to_accs.setdefault(seq, []).append(g["accession"])
    seq_group_of: dict[str, str] = {}
    for seq, accs in seq_to_accs.items():
        if len(set(accs)) > 1:  # only meaningful when >1 distinct accession shares it
            rep = sorted(accs)[0]
            for acc in accs:
                seq_group_of[acc] = rep

    out: list[dict] = []
    for key in order:
        g = groups[key]
        out.append({
            "accession": g["accession"],
            "type": g["type"],
            "n_papers": len(g["papers"]),
            "papers": g["papers"],
            "depositors": g["depositors"],
            "citers": g["citers"],
            "validated": _aggregate_validated(g["_validated"]),
            "best_confidence": max(g["_confidences"]) if g["_confidences"] else None,
            "canonical_sequence": g["canonical_sequence"],
            "sequence_group": seq_group_of.get(g["accession"]),
        })
    out.sort(key=lambda d: (-d["n_papers"], d["type"], d["accession"]))
    return out


_NRSET_COLUMNS = (
    "accession",
    "type",
    "n_papers",
    "papers",
    "depositors",
    "citers",
    "validated",
    "best_confidence",
    "sequence_group",
    "seq_len",
)


def export_nr_sets_csv(
    conn: sqlite3.Connection,
    path,
    collection: str | None = None,
) -> int:
    """Write the non-redundant accession set (§5); return the row count."""
    sets = nonredundant_accession_sets(conn, collection)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(_NRSET_COLUMNS)
        for s in sets:
            writer.writerow([
                s["accession"],
                s["type"],
                s["n_papers"],
                _join_list(s["papers"]),
                _join_list(s["depositors"]),
                _join_list(s["citers"]),
                "" if s["validated"] is None else int(s["validated"]),
                "" if s["best_confidence"] is None else s["best_confidence"],
                s["sequence_group"] or "",
                len(s["canonical_sequence"]) if s["canonical_sequence"] else 0,
            ])
    return len(sets)


# --------------------------------------------------------------------------- #
# Content summary — the at-a-glance corpus state (drives the test harness report)
# --------------------------------------------------------------------------- #


def corpus_summary(
    conn: sqlite3.Connection,
    collection: str | None = None,
) -> dict:
    """Summarise the deposited/undeposited content of the corpus (§11, §13).

    Complements :func:`ledger.run_report` (which covers paper status/errors) with
    the *content* side: structures by family + validation state, organism/protein/
    sequence coverage, non-redundant accession counts, and undeposited refs. Scope
    by ``collection`` (``None`` = whole corpus). Pure SQL; network-free.
    """
    where = "" if collection is None else " WHERE collection = ?"
    p: tuple = () if collection is None else (collection,)

    by_type: dict[str, dict] = {}
    for row in conn.execute(
        "SELECT type, "
        "  SUM(CASE WHEN validated=1 THEN 1 ELSE 0 END) AS validated, "
        "  SUM(CASE WHEN validated=0 THEN 1 ELSE 0 END) AS invalid, "
        "  SUM(CASE WHEN validated IS NULL THEN 1 ELSE 0 END) AS unvalidated, "
        "  COUNT(*) AS total "
        f"FROM structures{where} GROUP BY type",
        p,
    ).fetchall():
        by_type[row["type"]] = {
            "total": int(row["total"]),
            "validated": int(row["validated"]),
            "invalid": int(row["invalid"]),
            "unvalidated": int(row["unvalidated"]),
        }

    by_role: dict[str, int] = {
        row["role"] or "unknown": int(row["n"])
        for row in conn.execute(
            f"SELECT role, COUNT(*) AS n FROM structures{where} GROUP BY role", p
        ).fetchall()
    }

    def _scalar(sql: str) -> int:
        return int(conn.execute(sql, p).fetchone()[0])

    structures_total = _scalar(f"SELECT COUNT(*) FROM structures{where}")
    organism_pop = _scalar(
        f"SELECT COUNT(*) FROM structures{where}"
        + (" AND" if where else " WHERE") + " organism IS NOT NULL AND organism != ''"
    )
    protein_pop = _scalar(
        f"SELECT COUNT(*) FROM structures{where}"
        + (" AND" if where else " WHERE") + " protein IS NOT NULL AND protein != ''"
    )
    sequence_pop = _scalar(
        f"SELECT COUNT(*) FROM structures{where}"
        + (" AND" if where else " WHERE")
        + " canonical_sequence IS NOT NULL AND canonical_sequence != ''"
    )
    papers_with_structures = _scalar(
        f"SELECT COUNT(DISTINCT paper_doi) FROM structures{where}"
    )
    nr_sets = _scalar(
        f"SELECT COUNT(*) FROM (SELECT 1 FROM structures{where} GROUP BY type, accession)"
    )
    shared = int(conn.execute(
        f"SELECT COUNT(*) FROM (SELECT 1 FROM structures{where} "
        "GROUP BY type, accession HAVING COUNT(DISTINCT paper_doi) > 1)",
        p,
    ).fetchone()[0])

    data_refs_total = _scalar(f"SELECT COUNT(*) FROM data_references{where}")
    data_refs_by_type: dict[str, int] = {
        row["ref_type"]: int(row["n"])
        for row in conn.execute(
            f"SELECT ref_type, COUNT(*) AS n FROM data_references{where} GROUP BY ref_type",
            p,
        ).fetchall()
    }

    validated_total = sum(t["validated"] for t in by_type.values())
    invalid_total = sum(t["invalid"] for t in by_type.values())
    unvalidated_total = sum(t["unvalidated"] for t in by_type.values())

    return {
        "collection": collection,
        "structures_total": structures_total,
        "by_type": by_type,
        "by_role": by_role,
        "validated_total": validated_total,
        "invalid_total": invalid_total,
        "unvalidated_total": unvalidated_total,
        "organism_populated": organism_pop,
        "protein_populated": protein_pop,
        "sequence_populated": sequence_pop,
        "papers_with_structures": papers_with_structures,
        "nr_accession_sets": nr_sets,
        "accessions_shared_across_papers": shared,
        "data_references_total": data_refs_total,
        "data_refs_by_type": data_refs_by_type,
    }
