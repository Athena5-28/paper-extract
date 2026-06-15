"""Per-DOI status ledger inside the SQLite corpus store (§11).

The ledger owns the ``papers`` and ``anomalies`` tables of the single corpus
file (§11). It is three features at once: **resumability** (skip ``DONE``, retry
``FAILED``), **error reporting** (aggregate by :class:`ErrorClass`), and a
**coverage report** (counts by status). It speaks only the contract enums
(:class:`Status`, :class:`ErrorClass`) and stdlib ``sqlite3`` — no network, no
``datetime.now`` at import (timestamps come from SQL ``CURRENT_TIMESTAMP``).
"""

from __future__ import annotations

import sqlite3

from .models import ErrorClass, Status

# --------------------------------------------------------------------------- #
# Schema (§11) — pinned exactly; CREATE TABLE IF NOT EXISTS.
# --------------------------------------------------------------------------- #

_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers(
    doi TEXT PRIMARY KEY,
    title TEXT,
    source TEXT,
    year INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS anomalies(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doi TEXT NOT NULL,
    kind TEXT,
    detail TEXT,
    created_at TEXT
);
"""


def init_ledger(conn: sqlite3.Connection) -> None:
    """Create the ``papers`` + ``anomalies`` tables if absent (§11)."""
    conn.executescript(_SCHEMA)
    conn.commit()


# --------------------------------------------------------------------------- #
# papers — upsert + status
# --------------------------------------------------------------------------- #


def upsert_paper(
    conn: sqlite3.Connection,
    doi: str,
    title: str | None = None,
    source: str | None = None,
    year: int | None = None,
) -> None:
    """Insert a paper row or refresh its metadata, leaving ledger state intact.

    Status/error/attempts are *not* touched on update — only the embedder-owned
    metadata columns (§4, §11). COALESCE keeps an existing non-NULL value when
    the caller passes ``None``, so a metadata-poor re-ingest never erases data.
    """
    conn.execute(
        """
        INSERT INTO papers(doi, title, source, year, updated_at)
        VALUES(?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doi) DO UPDATE SET
            title = COALESCE(excluded.title, papers.title),
            source = COALESCE(excluded.source, papers.source),
            year = COALESCE(excluded.year, papers.year),
            updated_at = CURRENT_TIMESTAMP
        """,
        (doi, title, source, year),
    )
    conn.commit()


def get_status(conn: sqlite3.Connection, doi: str) -> Status:
    """Return the ledger :class:`Status` for ``doi`` (PENDING if unseen)."""
    row = conn.execute("SELECT status FROM papers WHERE doi = ?", (doi,)).fetchone()
    if row is None:
        return Status.PENDING
    return Status(row[0])


def set_status(conn: sqlite3.Connection, doi: str, status: Status) -> None:
    """Set ``doi``'s status and stamp ``updated_at`` via SQL CURRENT_TIMESTAMP.

    Upserts the paper if unseen, so a status can be set before metadata lands.
    """
    conn.execute(
        """
        INSERT INTO papers(doi, status, updated_at)
        VALUES(?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doi) DO UPDATE SET
            status = excluded.status,
            updated_at = CURRENT_TIMESTAMP
        """,
        (doi, status.value),
    )
    conn.commit()


def record_error(
    conn: sqlite3.Connection,
    doi: str,
    error: ErrorClass,
    note: str | None = None,
) -> None:
    """Mark ``doi`` FAILED with an :class:`ErrorClass` and optional note (§11).

    The run report aggregates by *where* it failed, so the error class is the
    key signal; FAILED stays retryable (see :func:`should_process`).
    """
    conn.execute(
        """
        INSERT INTO papers(doi, status, error, notes, updated_at)
        VALUES(?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doi) DO UPDATE SET
            status = excluded.status,
            error = excluded.error,
            notes = COALESCE(excluded.notes, papers.notes),
            updated_at = CURRENT_TIMESTAMP
        """,
        (doi, Status.FAILED.value, error.value, note),
    )
    conn.commit()


def increment_attempts(conn: sqlite3.Connection, doi: str) -> int:
    """Bump and return ``doi``'s attempt counter (upserting if unseen) (§11)."""
    conn.execute(
        """
        INSERT INTO papers(doi, attempts, updated_at)
        VALUES(?, 1, CURRENT_TIMESTAMP)
        ON CONFLICT(doi) DO UPDATE SET
            attempts = papers.attempts + 1,
            updated_at = CURRENT_TIMESTAMP
        """,
        (doi,),
    )
    conn.commit()
    row = conn.execute("SELECT attempts FROM papers WHERE doi = ?", (doi,)).fetchone()
    return int(row[0]) if row is not None else 0


# --------------------------------------------------------------------------- #
# anomalies — human-review flags, distinct from hard errors (§11)
# --------------------------------------------------------------------------- #


def add_anomaly(conn: sqlite3.Connection, doi: str, kind: str, detail: str) -> None:
    """Append a human-review anomaly for ``doi`` (distinct from errors) (§11)."""
    conn.execute(
        """
        INSERT INTO anomalies(doi, kind, detail, created_at)
        VALUES(?, ?, ?, CURRENT_TIMESTAMP)
        """,
        (doi, kind, detail),
    )
    conn.commit()


# --------------------------------------------------------------------------- #
# Resumability + reporting (§11)
# --------------------------------------------------------------------------- #


def should_process(conn: sqlite3.Connection, doi: str) -> bool:
    """True unless ``doi`` is DONE or SKIPPED_DUPLICATE (§11).

    Resumability: skip terminal-success/duplicate states; FAILED is retryable so
    a code fix can be replayed against the cache (§11, §14).
    """
    status = get_status(conn, doi)
    return status not in (Status.DONE, Status.SKIPPED_DUPLICATE)


def run_report(conn: sqlite3.Connection) -> dict:
    """Aggregate the ledger into a coverage/error report (§11).

    Returns counts by status, counts by error class, the anomaly list, and a
    totals block — so a 700-paper run reads by *where it leaked*, not as a pile.
    """
    counts_by_status: dict[str, int] = {
        row[0]: int(row[1])
        for row in conn.execute(
            "SELECT status, COUNT(*) FROM papers GROUP BY status"
        ).fetchall()
    }
    counts_by_error: dict[str, int] = {
        row[0]: int(row[1])
        for row in conn.execute(
            "SELECT error, COUNT(*) FROM papers "
            "WHERE error IS NOT NULL GROUP BY error"
        ).fetchall()
    }
    anomalies: list[dict] = [
        {
            "id": row[0],
            "doi": row[1],
            "kind": row[2],
            "detail": row[3],
            "created_at": row[4],
        }
        for row in conn.execute(
            "SELECT id, doi, kind, detail, created_at FROM anomalies ORDER BY id"
        ).fetchall()
    ]

    total_papers = int(
        conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    )
    done = counts_by_status.get(Status.DONE.value, 0)
    failed = counts_by_status.get(Status.FAILED.value, 0)
    skipped = counts_by_status.get(Status.SKIPPED_DUPLICATE.value, 0)

    return {
        "counts_by_status": counts_by_status,
        "counts_by_error": counts_by_error,
        "anomalies": anomalies,
        "totals": {
            "papers": total_papers,
            "done": done,
            "failed": failed,
            "skipped_duplicate": skipped,
            "anomalies": len(anomalies),
        },
    }


def render_report(report: dict) -> str:
    """Render :func:`run_report` output as a human-readable text block (§11)."""
    totals = report.get("totals", {})
    counts_by_status = report.get("counts_by_status", {})
    counts_by_error = report.get("counts_by_error", {})
    anomalies = report.get("anomalies", [])

    lines: list[str] = []
    lines.append("=== litextract run report ===")
    lines.append(f"papers total:      {totals.get('papers', 0)}")
    lines.append(f"  done:            {totals.get('done', 0)}")
    lines.append(f"  failed:          {totals.get('failed', 0)}")
    lines.append(f"  skipped (dup):   {totals.get('skipped_duplicate', 0)}")
    lines.append(f"  anomalies:       {totals.get('anomalies', 0)}")

    lines.append("")
    lines.append("-- counts by status --")
    if counts_by_status:
        for status in sorted(counts_by_status):
            lines.append(f"  {status:<20} {counts_by_status[status]}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("-- counts by error --")
    if counts_by_error:
        for error in sorted(counts_by_error):
            lines.append(f"  {error:<28} {counts_by_error[error]}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("-- anomalies --")
    if anomalies:
        for a in anomalies:
            lines.append(
                f"  [{a.get('kind')}] {a.get('doi')}: {a.get('detail')}"
            )
    else:
        lines.append("  (none)")

    return "\n".join(lines)
