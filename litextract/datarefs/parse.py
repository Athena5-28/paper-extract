"""Parse a downloaded undeposited-data file into a normalised payload (§9 parse).

Dispatches on file type and writes a compact ``parsed_payload`` onto the
:class:`DataReference` (a sequence, a multi-record FASTA summary, or a table
summary). Targets the **clean formats** at the rung-2 boundary only (§9, §14):

* **FASTA** (``.fasta``/``.fa``/``.faa``/``.fna``) → Biopython ``SeqIO`` → the
  sequence(s); multi-record files are summarised.
* **``.pdb`` / ``.cif`` / ``.mmcif`` / ``.ent``** → ``gemmi`` → per-chain SEQRES
  sequence (better mmCIF support than Biopython, §9).
* **``.xlsx``** → pandas / openpyxl → a compact table summary (shape + columns +
  a head preview) for mutant/construct tables (§9).

Supplementary-**PDF** parsing is **deferred** (rung 3, §9/§19): a ``.pdf`` is
skipped with a note, not parsed.

All heavy/native dependencies are imported **lazily inside the dispatch helpers**,
so this module imports with only the stdlib present. Every helper is wrapped:
a missing dependency or a malformed file leaves ``parsed_payload`` as a note and
**never raises** (§9).
"""

from __future__ import annotations

from pathlib import Path

from litextract.models import DataReference

# Extension groups (lowercase, with dot). Drives dispatch (§9 parse stage).
_FASTA_EXTS = (".fasta", ".fa", ".faa", ".fna", ".fas", ".mfa")
_STRUCT_EXTS = (".cif", ".mmcif", ".pdb", ".ent")
_XLSX_EXTS = (".xlsx", ".xlsm")
_TABLE_EXTS = (".csv", ".tsv")
_PDF_EXTS = (".pdf",)

# Cap how much of a sequence/summary we store so the payload stays compact (§3).
_SEQ_PREVIEW = 4000
_MAX_RECORDS = 50


def dispatch_ext(path: Path) -> str:
    """Recover the *meaningful* extension for type dispatch (§9).

    The §6 cache stores every blob as ``<key>.bin``, and the fetch stage names
    the key ``<sha16>.<realext>`` — so a downloaded ``.xlsx`` lands on disk as
    ``<sha16>.xlsx.bin``. Dispatching on ``Path.suffix`` would see ``.bin`` and
    miss the type. This returns the suffix *before* a trailing ``.bin`` (the real
    type), or the plain final suffix for ordinary files (e.g. a unit-test
    ``foo.fasta``). Empty string when there is no usable extension.
    """
    sufs = [s.lower() for s in path.suffixes]
    if not sufs:
        return ""
    if sufs[-1] == ".bin" and len(sufs) >= 2:
        return sufs[-2]
    return sufs[-1]


def _note(ref: DataReference, text: str) -> None:
    """Append a parse note without clobbering any earlier (fetch) note."""
    if ref.parsed_payload:
        ref.parsed_payload = f"{ref.parsed_payload}\n[parse] {text}"
    else:
        ref.parsed_payload = f"[parse] {text}"


def _set_payload(ref: DataReference, text: str) -> None:
    """Set the normalised payload (replacing any prior fetch-stage note)."""
    ref.parsed_payload = text


def parse_dataref(ref: DataReference, cfg: object) -> DataReference:
    """Parse ``ref.file_path`` into ``ref.parsed_payload`` by file type (§9).

    No-op (with a note) when there is no downloaded file. PDF supplements are
    skipped (rung 3, deferred). Never raises — a parse failure becomes a note.
    """
    if not ref.file_path:
        _note(ref, "no downloaded file to parse")
        return ref

    path = Path(ref.file_path)
    if not path.exists():
        _note(ref, f"file_path does not exist: {ref.file_path}")
        return ref

    ext = dispatch_ext(path)
    try:
        if ext in _FASTA_EXTS:
            _parse_fasta(ref, path)
        elif ext in _STRUCT_EXTS:
            _parse_structure(ref, path)
        elif ext in _XLSX_EXTS:
            _parse_xlsx(ref, path)
        elif ext in _TABLE_EXTS:
            _parse_delimited(ref, path)
        elif ext in _PDF_EXTS:
            # Rung 3, deferred (§9/§19): supplementary-PDF parsing skipped.
            _note(ref, "supplementary-PDF parsing deferred (rung 3)")
        else:
            # Sniff content: some downloads land as .bin even though they are FASTA.
            if not _sniff_and_parse(ref, path):
                _note(ref, f"unsupported file type for parse: {ext or '(none)'}")
    except Exception as exc:  # parse must never crash the run (§9)
        _note(ref, f"parse error: {exc!r}")
    return ref


# --------------------------------------------------------------------------- #
# FASTA → Biopython SeqIO (§9)
# --------------------------------------------------------------------------- #


def _parse_fasta(ref: DataReference, path: Path) -> None:
    try:
        from Bio import SeqIO  # lazy (§9): keeps the module stdlib-importable
    except Exception:
        # Fall back to a tiny stdlib FASTA reader so we still recover the sequence.
        seqs = _read_fasta_stdlib(path)
        if seqs:
            _emit_fasta_summary(ref, seqs)
        else:
            _note(ref, "biopython unavailable and no FASTA records found")
        return

    records = []
    try:
        for rec in SeqIO.parse(str(path), "fasta"):
            records.append((rec.id or "", str(rec.seq)))
            if len(records) >= _MAX_RECORDS:
                break
    except Exception as exc:
        _note(ref, f"SeqIO parse failed: {exc!r}")
        return
    if not records:
        # Biopython parsed zero records — try the stdlib reader before giving up.
        records = _read_fasta_stdlib(path)
    if not records:
        _note(ref, "no FASTA records found")
        return
    _emit_fasta_summary(ref, records)


def _read_fasta_stdlib(path: Path) -> list[tuple[str, str]]:
    """Minimal stdlib FASTA reader (fallback when Biopython is absent)."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith(">"):
                    if header is not None:
                        records.append((header, "".join(chunks)))
                        if len(records) >= _MAX_RECORDS:
                            return records
                    header = line[1:].split()[0] if len(line) > 1 else ""
                    chunks = []
                elif header is not None:
                    chunks.append(line.strip())
            if header is not None:
                records.append((header, "".join(chunks)))
    except OSError:
        return []
    return records


def _emit_fasta_summary(ref: DataReference, records: list[tuple[str, str]]) -> None:
    """Write a compact payload: the sequence for one record, a summary for many."""
    if len(records) == 1:
        rid, seq = records[0]
        _set_payload(ref, seq[:_SEQ_PREVIEW])
    else:
        lines = [f"{len(records)} sequences:"]
        for rid, seq in records[:_MAX_RECORDS]:
            lines.append(f">{rid} (len={len(seq)}) {seq[:120]}")
        _set_payload(ref, "\n".join(lines)[: _SEQ_PREVIEW * 2])


# --------------------------------------------------------------------------- #
# .pdb / .cif → gemmi SEQRES (§9)
# --------------------------------------------------------------------------- #


def _parse_structure(ref: DataReference, path: Path) -> None:
    try:
        import gemmi  # lazy (§9)
    except Exception:
        _note(ref, "gemmi unavailable; cannot parse coordinates")
        return
    try:
        st = gemmi.read_structure(str(path))
    except Exception as exc:
        _note(ref, f"gemmi failed to read structure: {exc!r}")
        return

    chains: list[str] = []
    try:
        # Prefer entity polymer sequences (SEQRES-equivalent) when available.
        for entity in getattr(st, "entities", []) or []:
            full = getattr(entity, "full_sequence", None)
            if full:
                one = gemmi.one_letter_code(full)
                if one:
                    name = getattr(entity, "name", "") or "?"
                    chains.append(f"{name}:{one}")
        if not chains:
            # Fall back to per-chain residue sequence from the first model.
            model = st[0] if len(st) else None
            if model is not None:
                for chain in model:
                    seq = gemmi.one_letter_code([r.name for r in chain])
                    seq = seq.replace("X", "") if seq else seq
                    if seq:
                        chains.append(f"{chain.name}:{seq}")
    except Exception as exc:
        _note(ref, f"gemmi sequence extraction failed: {exc!r}")
        return

    if not chains:
        _note(ref, "structure parsed but no polymer sequence recovered")
        return
    name = getattr(st, "name", "") or path.stem
    payload = f"structure {name}; {len(chains)} chain(s)\n" + "\n".join(chains)
    _set_payload(ref, payload[: _SEQ_PREVIEW * 2])


# --------------------------------------------------------------------------- #
# .xlsx → pandas/openpyxl table summary (§9)
# --------------------------------------------------------------------------- #


def _parse_xlsx(ref: DataReference, path: Path) -> None:
    try:
        import pandas as pd  # lazy (§9)
    except Exception:
        _parse_xlsx_openpyxl(ref, path)
        return
    try:
        sheets = pd.read_excel(str(path), sheet_name=None, nrows=200)
    except Exception as exc:
        _note(ref, f"pandas could not read xlsx: {exc!r}")
        _parse_xlsx_openpyxl(ref, path)
        return
    if not sheets:
        _note(ref, "xlsx had no sheets")
        return
    parts: list[str] = []
    for sheet_name, df in sheets.items():
        cols = [str(c) for c in list(df.columns)[:30]]
        parts.append(
            f"sheet '{sheet_name}': {df.shape[0]} rows x {df.shape[1]} cols; "
            f"columns={cols}"
        )
        head = df.head(3).to_dict(orient="records")
        parts.append(f"  head={head}")
    _set_payload(ref, "\n".join(parts)[: _SEQ_PREVIEW * 2])


def _parse_xlsx_openpyxl(ref: DataReference, path: Path) -> None:
    """openpyxl fallback for a compact xlsx summary (§9) when pandas is absent."""
    try:
        from openpyxl import load_workbook  # lazy (§9)
    except Exception:
        _note(ref, "neither pandas nor openpyxl available for xlsx")
        return
    try:
        wb = load_workbook(str(path), read_only=True, data_only=True)
    except Exception as exc:
        _note(ref, f"openpyxl could not read xlsx: {exc!r}")
        return
    parts: list[str] = []
    for ws in wb.worksheets:
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        cols = [str(c) for c in (header or ()) if c is not None][:30]
        nrows = ws.max_row if ws.max_row is not None else "?"
        parts.append(
            f"sheet '{ws.title}': ~{nrows} rows x {ws.max_column or 0} cols; "
            f"columns={cols}"
        )
    try:
        wb.close()
    except Exception:
        pass
    _set_payload(ref, "\n".join(parts)[: _SEQ_PREVIEW * 2])


# --------------------------------------------------------------------------- #
# .csv / .tsv → lightweight stdlib summary (§9 tabular)
# --------------------------------------------------------------------------- #


def _parse_delimited(ref: DataReference, path: Path) -> None:
    import csv  # stdlib

    delim = "\t" if dispatch_ext(path) == ".tsv" else ","
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh, delimiter=delim)
            rows = []
            for i, row in enumerate(reader):
                rows.append(row)
                if i >= 200:
                    break
    except OSError as exc:
        _note(ref, f"could not read delimited file: {exc!r}")
        return
    if not rows:
        _note(ref, "delimited file was empty")
        return
    header = rows[0][:30]
    ncols = max((len(r) for r in rows), default=0)
    _set_payload(
        ref,
        f"delimited table: ~{len(rows)} rows x {ncols} cols; columns={header}",
    )


# --------------------------------------------------------------------------- #
# Content sniffing for extension-less downloads (.bin)
# --------------------------------------------------------------------------- #


def _sniff_and_parse(ref: DataReference, path: Path) -> bool:
    """Try to recognise FASTA / structure by content for ``.bin`` downloads (§9)."""
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False

    # xlsx and modern .pdb/.cif are different; cheaply detect FASTA / CIF / PDB.
    if head[:1] == b">":
        _parse_fasta(ref, path)
        return True
    if head[:4] == b"PK\x03\x04":
        # ZIP container — an .xlsx (Office Open XML) workbook downloaded without a
        # usable extension. Route to the xlsx parser (§9 tabular).
        _parse_xlsx(ref, path)
        return True
    text_head = head.decode("utf-8", errors="replace")
    lowered = text_head.lower()
    if "data_" in lowered and "loop_" in lowered:
        _parse_structure(ref, path)
        return True
    if text_head[:6] in ("HEADER", "ATOM  ", "SEQRES") or "\nATOM  " in text_head:
        _parse_structure(ref, path)
        return True
    return False
