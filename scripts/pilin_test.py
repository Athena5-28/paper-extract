#!/usr/bin/env python3
"""Pilin end-to-end test harness — run the whole pipeline over the 704-paper
"Pilin" bioRxiv search and emit an at-a-glance report, repeatably.

Purpose
-------
A development loop for iterating on fetching/extraction (esp. while working out
how to get past the bioRxiv Cloudflare wall): make a change, run this, read the
report, compare to the previous run. Each run is numbered ``test_N`` and diffed
against ``test_(N-1)`` so the effect of a change is visible at a glance.

What it does
------------
1. **Search** — obtain the Pilin paper set (expected 704). By default it reads
   the frozen DOI list from the shared corpus (deterministic); ``--live`` instead
   re-runs the embedder's OpenAlex "Pilin" search (needs ``litembed`` + network,
   and the count drifts — not guaranteed 704).
2. **Extract** — reprocess the papers so extractor/GROBID/organism changes take
   effect. ``--mode cache`` (default) reprocesses only the cache-warm full-text
   papers offline; ``--mode fetch`` reprocesses *all* papers and exercises the
   live fetch/Cloudflare path; ``--mode snapshot`` skips reprocessing.
3. **Validate** — (on by default) existence-check every structure's accession
   against its source DB (RCSB / UniProt / EMDB / ENA / NCBI), so the new
   ENA/GenBank validators and the validated counts show up in the report.
4. **Report** — write ``output/tests/test_N.{md,json}`` plus the structures /
   undeposited / non-redundant-set CSVs, with a delta vs the previous run.

Safety: by default the run is made against an **isolated copy** of the corpus
(SQLite + fetch cache), so the canonical 704-paper store is never perturbed. Pass
``--in-place`` to run against the real corpus.

Usage
-----
    python3 scripts/pilin_test.py                 # cache mode, validate, isolated copy
    python3 scripts/pilin_test.py --mode fetch    # exercise the live fetch wall
    python3 scripts/pilin_test.py --mode snapshot --no-validate   # pure report
    python3 scripts/pilin_test.py --limit 20      # quick smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from litextract import corpus as corpus_mod  # noqa: E402
from litextract import extract as extract_mod  # noqa: E402
from litextract import ledger as ledger_mod  # noqa: E402
from litextract.config import Config  # noqa: E402
from litextract.fetch import cache_key, cache_paths  # noqa: E402
from litextract.models import Status  # noqa: E402

DEFAULT_EMAIL = os.environ.get("LITEXTRACT_EMAIL", "995Liberty@gmail.com")
DEFAULT_CORPUS = os.environ.get(
    "LITEXTRACT_CORPUS_DIR", str(ROOT / "corpus")
)
PILIN_QUERY = "Pilin"


# --------------------------------------------------------------------------- #
# Step 1 — acquire the Pilin paper set
# --------------------------------------------------------------------------- #


def pilin_dois_from_corpus(corpus_dir: Path) -> list[str]:
    """The frozen 704 Pilin DOIs straight from the shared corpus (deterministic)."""
    db = Path(corpus_dir) / corpus_mod.CORPUS_DB_FILENAME
    if not db.exists():
        return []
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute(
            "SELECT DISTINCT p.doi FROM papers p "
            "JOIN query_papers qp ON qp.doi = p.doi "
            "JOIN queries q ON q.query_id = qp.query_id "
            "WHERE q.query = ? ORDER BY p.doi",
            (PILIN_QUERY,),
        ).fetchall()
        dois = [r[0] for r in rows]
        if not dois:  # fall back to source tag if provenance is absent
            dois = [
                r[0] for r in con.execute(
                    "SELECT doi FROM papers WHERE LOWER(source)='biorxiv' ORDER BY doi"
                ).fetchall()
            ]
        return dois
    finally:
        con.close()


def pilin_papers_live():
    """Re-run the embedder's OpenAlex 'Pilin' bioRxiv search → papers DataFrame.

    Returns ``(papers_df, count)`` or ``(None, 0)`` if ``litembed`` / network are
    unavailable. The count drifts run-to-run (OpenAlex recall + abstract-less
    drops), so callers must NOT hard-assert == 704.
    """
    try:
        from litembed import openalex_client
        from litembed.query import build_openalex_filter, QueryRow
        from litembed.export import papers_dataframe
    except Exception as exc:  # litembed not importable from the litextract venv
        print(f"  [live] litembed unavailable ({exc!r}); using the frozen corpus list")
        return None, 0
    try:
        flt = build_openalex_filter([QueryRow(field="All", text=PILIN_QUERY)])
        total = openalex_client.count_results(flt)
        res = openalex_client.fetch_papers(flt, max_results=total)
        papers = getattr(res, "papers", res)
        df = papers_dataframe(papers, [""] * len(papers))
        return df, len(df)
    except Exception as exc:
        print(f"  [live] OpenAlex search failed ({exc!r}); using the frozen corpus list")
        return None, 0


# --------------------------------------------------------------------------- #
# Corpus isolation + status reset
# --------------------------------------------------------------------------- #


def copy_corpus(src: Path, dst: Path) -> None:
    """Copy the corpus dir (SQLite + .bin/.meta fetch cache) for an isolated run."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def warm_dois(corpus_dir: Path, dois: list[str]) -> set[str]:
    """DOIs whose raw doc is in the fetch cache (reprocessable with no network)."""
    warm: set[str] = set()
    for doi in dois:
        bin_path, _ = cache_paths(corpus_dir, cache_key(doi))
        if Path(bin_path).exists():
            warm.add(doi)
    return warm


def reset_status(conn: sqlite3.Connection, dois, status: Status = Status.PENDING) -> int:
    """Reset the ledger status of ``dois`` so the next run reprocesses them (§11).

    Also clears each paper's prior anomalies: a §11 recompute should *recompute*
    a paper's anomaly state, not append duplicate ``abstract_fallback`` /
    ``grobid_fallback`` rows on every re-run (which would inflate the report).
    """
    dois = list(dois)
    for doi in dois:
        conn.execute(
            "UPDATE papers SET status=?, error=NULL WHERE doi=?",
            (status.value, doi),
        )
        conn.execute("DELETE FROM anomalies WHERE doi=?", (doi,))
    conn.commit()
    return len(dois)


def write_dois_csv(dois: list[str], path: Path, papers_df=None) -> None:
    """Write a litextract-shaped input CSV (paper_id=DOI, + abstract if live)."""
    if papers_df is not None:
        papers_df.to_csv(path, index=False)
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["paper_id", "source"])
        for doi in dois:
            w.writerow([doi, "biorxiv"])


# --------------------------------------------------------------------------- #
# Validation pass (covers ALL structures, independent of reprocessing)
# --------------------------------------------------------------------------- #


def enrich_organisms(conn: sqlite3.Connection, collection: str) -> int:
    """Run the key-free organism/protein heuristic over every stored structure (§2).

    Offline, fill-blank: scans each structure's already-saved contexts so the
    columns populate corpus-wide (incl. abstract-only papers not reprocessed this
    run). Returns the number of rows whose organism/protein changed.
    """
    ents = corpus_mod.load_structures(conn, collection)
    n = 0
    for e in ents:
        before = (e.organism, e.protein)
        extract_mod.enrich_organism_protein([e])
        if (e.organism, e.protein) != before:
            conn.execute(
                "UPDATE structures SET organism=?, protein=? "
                "WHERE accession=? AND paper_doi=?",
                (e.organism, e.protein, e.accession, e.paper_doi),
            )
            n += 1
    conn.commit()
    return n


def revalidate(conn: sqlite3.Connection, cfg: Config, collection: str, progress=None) -> dict:
    """Existence-check every structure's accession against its source DB (§8).

    Writes the fresh verdict directly (so a True→None/False is reflected, unlike
    the depositor-only upsert which never downgrades). Pulls the canonical
    sequence for newly-validated PDB/UniProt accessions. Network; politely
    throttled by ``cfg.min_interval_s``.
    """
    ents = corpus_mod.load_structures(conn, collection)
    counts = {"checked": 0, "validated": 0, "invalid": 0, "unknown": 0, "sequences": 0}
    for i, e in enumerate(ents, 1):
        verdict = extract_mod.validate_accession(e.accession, e.type, cfg=cfg)
        seq = e.canonical_sequence
        if verdict is True and not seq:
            seq = extract_mod.fetch_canonical_sequence(e.accession, e.type, cfg=cfg)
            if seq:
                counts["sequences"] += 1
        e.validated = verdict
        e.canonical_sequence = seq
        extract_mod.score_confidence(e)
        conn.execute(
            "UPDATE structures SET validated=?, canonical_sequence=?, confidence=? "
            "WHERE accession=? AND paper_doi=?",
            (
                None if verdict is None else int(bool(verdict)),
                seq,
                e.confidence,
                e.accession,
                e.paper_doi,
            ),
        )
        counts["checked"] += 1
        counts["validated" if verdict is True else "invalid" if verdict is False else "unknown"] += 1
        if progress:
            progress(i, len(ents), e.accession, verdict)
        if cfg.min_interval_s:
            time.sleep(cfg.min_interval_s)
    conn.commit()
    return counts


# --------------------------------------------------------------------------- #
# Report assembly
# --------------------------------------------------------------------------- #


def assemble_report(conn: sqlite3.Connection, collection: str, dois: list[str]) -> dict:
    """Combine ledger status, content summary, NR sets + anomaly rollup → dict."""
    ledger_rep = ledger_mod.run_report(conn)
    summary = corpus_mod.corpus_summary(conn, collection=collection)

    # Count DISTINCT papers per anomaly kind (not anomaly rows): a paper can carry
    # the same kind more than once across re-runs, so row counts over-state it.
    anomaly_kinds: dict[str, int] = {
        (row[0] or "unknown"): int(row[1])
        for row in conn.execute(
            "SELECT kind, COUNT(DISTINCT doi) FROM anomalies GROUP BY kind"
        ).fetchall()
    }

    nr = corpus_mod.nonredundant_accession_sets(conn, collection=collection)
    shared = [g for g in nr if g["n_papers"] > 1]

    totals = ledger_rep.get("totals", {})
    abstract_only = anomaly_kinds.get("abstract_fallback", 0)
    done = totals.get("done", 0)
    return {
        "search": {"query": PILIN_QUERY, "dois_in_set": len(dois)},
        "status": {
            "papers": totals.get("papers", 0),
            "done": done,
            "failed": totals.get("failed", 0),
            "skipped_duplicate": totals.get("skipped_duplicate", 0),
            "counts_by_status": ledger_rep.get("counts_by_status", {}),
            "counts_by_error": ledger_rep.get("counts_by_error", {}),
            "abstract_only_papers": abstract_only,
            "full_text_papers": max(0, done - abstract_only),
            "grobid_fallbacks": anomaly_kinds.get("grobid_fallback", 0),
            "anomaly_kinds": anomaly_kinds,
        },
        "structures": summary,
        "nr_sets": {
            "total": len(nr),
            "shared_across_papers": len(shared),
            "top_shared": [
                {"accession": g["accession"], "type": g["type"], "n_papers": g["n_papers"]}
                for g in shared[:15]
            ],
        },
    }


def _delta(cur: int, prev) -> str:
    if prev is None:
        return ""
    d = cur - prev
    if d > 0:
        return f" (+{d})"
    if d < 0:
        return f" ({d})"
    return " (=)"


def render_markdown(report: dict, meta: dict, prev: dict | None) -> str:
    st = report["status"]
    su = report["structures"]
    nr = report["nr_sets"]
    pst = (prev or {}).get("status", {})
    psu = (prev or {}).get("structures", {})

    L: list[str] = []
    L.append(f"# Pilin extraction test — {meta['name']}")
    L.append("")
    L.append(f"- **When:** {meta['when']}")
    L.append(f"- **Mode:** `{meta['mode']}`  ·  **scope:** {meta['scope']}  ·  "
             f"**validate:** {meta['validate']}  ·  **live search:** {meta['live']}")
    L.append(f"- **Corpus:** `{meta['corpus']}`{'  (isolated copy)' if meta['isolated'] else '  (in-place)'}")
    L.append(f"- **Collection:** `{meta['collection']}`  ·  **duration:** {meta['duration_s']:.1f}s")
    if prev is not None:
        L.append(f"- **Compared to:** `{meta['prev_name']}`")
    L.append("")

    # 1. Search
    L.append("## 1. Search")
    expect = 704
    found = report["search"]["dois_in_set"]
    flag = "✅" if found == expect else "⚠️"
    L.append(f"- Pilin set: **{found}** papers {flag} (expected {expect})")
    L.append("")

    # 2. Pipeline status
    L.append("## 2. Pipeline status")
    L.append("")
    L.append("| metric | value |")
    L.append("|---|---|")
    L.append(f"| papers | {st['papers']}{_delta(st['papers'], pst.get('papers'))} |")
    L.append(f"| done | {st['done']}{_delta(st['done'], pst.get('done'))} |")
    L.append(f"| failed | {st['failed']}{_delta(st['failed'], pst.get('failed'))} |")
    L.append(f"| **full-text** papers | {st['full_text_papers']}{_delta(st['full_text_papers'], pst.get('full_text_papers'))} |")
    L.append(f"| abstract-only papers | {st['abstract_only_papers']}{_delta(st['abstract_only_papers'], pst.get('abstract_only_papers'))} |")
    L.append(f"| GROBID→text fallbacks | {st['grobid_fallbacks']} |")
    L.append("")
    if st["counts_by_error"]:
        L.append("**Errors:** " + ", ".join(f"`{k}`={v}" for k, v in sorted(st["counts_by_error"].items())))
        L.append("")
    if st["anomaly_kinds"]:
        L.append("**Anomalies:** " + ", ".join(f"`{k}`={v}" for k, v in sorted(st["anomaly_kinds"].items())))
        L.append("")

    # 3. Structures
    L.append("## 3. Deposited structures")
    L.append("")
    L.append(f"- total: **{su['structures_total']}**{_delta(su['structures_total'], psu.get('structures_total'))}  ·  "
             f"across {su['papers_with_structures']} papers")
    L.append("")
    L.append("| family | total | validated | invalid | unvalidated |")
    L.append("|---|---|---|---|---|")
    for fam in sorted(su["by_type"]):
        t = su["by_type"][fam]
        L.append(f"| {fam} | {t['total']} | {t['validated']} | {t['invalid']} | {t['unvalidated']} |")
    L.append(f"| **all** | {su['structures_total']} | {su['validated_total']}"
             f"{_delta(su['validated_total'], psu.get('validated_total'))} | {su['invalid_total']} | {su['unvalidated_total']} |")
    L.append("")
    L.append("**Roles:** " + ", ".join(f"`{r}`={n}" for r, n in sorted(su["by_role"].items())))
    L.append("")

    # 4. Linking
    L.append("## 4. Organism / protein / sequence linking")
    L.append("")
    tot = su["structures_total"] or 1
    L.append(f"- organism populated: **{su['organism_populated']}**/{su['structures_total']}"
             f"{_delta(su['organism_populated'], psu.get('organism_populated'))}")
    L.append(f"- protein populated: **{su['protein_populated']}**/{su['structures_total']}"
             f"{_delta(su['protein_populated'], psu.get('protein_populated'))}")
    L.append(f"- canonical sequence populated: **{su['sequence_populated']}**/{su['structures_total']}"
             f"{_delta(su['sequence_populated'], psu.get('sequence_populated'))}")
    L.append("")

    # 5. Non-redundant sets
    L.append("## 5. Non-redundant accession sets")
    L.append("")
    L.append(f"- distinct accessions: **{nr['total']}**  ·  shared across >1 paper: **{nr['shared_across_papers']}**")
    if nr["top_shared"]:
        L.append("")
        L.append("| accession | type | #papers |")
        L.append("|---|---|---|")
        for g in nr["top_shared"]:
            L.append(f"| {g['accession']} | {g['type']} | {g['n_papers']} |")
    L.append("")

    # 6. Undeposited
    L.append("## 6. Undeposited data references (B/C)")
    L.append("")
    L.append(f"- total: **{su['data_references_total']}**")
    if su["data_refs_by_type"]:
        L.append("- by type: " + ", ".join(f"`{k}`={v}" for k, v in sorted(su["data_refs_by_type"].items())))
    L.append("")

    # Files
    L.append("## Artifacts")
    for f in meta["artifacts"]:
        L.append(f"- `{f}`")
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Test numbering
# --------------------------------------------------------------------------- #


def next_test_n(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = [p.stem for p in out_dir.glob("test_*.md")]
    nums = []
    for s in existing:
        try:
            nums.append(int(s.split("_", 1)[1]))
        except (ValueError, IndexError):
            pass
    return (max(nums) + 1) if nums else 1


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pilin end-to-end extraction test harness")
    ap.add_argument("--corpus", default=DEFAULT_CORPUS, help="canonical corpus dir")
    ap.add_argument("--email", default=DEFAULT_EMAIL, help="contact email (Crossref/etc)")
    ap.add_argument("--out", default=str(ROOT / "output" / "tests"), help="output folder")
    ap.add_argument("--mode", choices=["cache", "fetch", "snapshot"], default="cache",
                    help="cache=reprocess warm docs offline; fetch=reprocess ALL (network); "
                         "snapshot=no reprocess")
    ap.add_argument("--collection", default="global")
    ap.add_argument("--limit", type=int, default=None, help="cap papers (quick smoke)")
    ap.add_argument("--validate", dest="validate", action="store_true", default=True)
    ap.add_argument("--no-validate", dest="validate", action="store_false")
    ap.add_argument("--live", action="store_true", help="re-run the live OpenAlex Pilin search")
    ap.add_argument("--in-place", action="store_true", help="mutate the real corpus (no copy)")
    ap.add_argument("--keep-work", action="store_true", help="keep the isolated corpus copy")
    ap.add_argument("--min-interval", type=float, default=0.34,
                    help="per-request floor seconds for validation (NCBI ≤3/s)")
    args = ap.parse_args(argv)

    t0 = time.time()
    canonical = Path(args.corpus)
    out_dir = Path(args.out)
    n = next_test_n(out_dir)
    name = f"test_{n}"
    print(f"=== Pilin test harness — {name} (mode={args.mode}, validate={args.validate}) ===")

    # -- step 1: acquire DOIs ------------------------------------------------ #
    papers_df, live_count = (pilin_papers_live() if args.live else (None, 0))
    dois = pilin_dois_from_corpus(canonical)
    if papers_df is not None:
        live_dois = [str(d) for d in papers_df.get("paper_id", []) if str(d).strip()]
        if live_dois:
            dois = live_dois
    if args.limit:
        dois = dois[: args.limit]
        if papers_df is not None:
            papers_df = papers_df.head(args.limit)
    print(f"  search: {len(dois)} Pilin DOIs"
          + (f" (live OpenAlex count={live_count})" if args.live else " (frozen corpus list)"))
    if not dois:
        print("  ERROR: no Pilin DOIs found in the corpus and no live search — aborting.")
        return 2

    # -- isolate the corpus -------------------------------------------------- #
    if args.in_place:
        work_corpus = canonical
        isolated = False
    else:
        work_corpus = out_dir / f".work_{name}" / "corpus"
        print(f"  copying corpus → isolated work dir ({work_corpus.parent}) …")
        copy_corpus(canonical, work_corpus)
        isolated = True

    cfg = Config(
        email=args.email,
        corpus_dir=work_corpus,
        output_dir=out_dir / f".work_{name}" / "out" if isolated else out_dir / f".work_{name}_out",
        collection=args.collection,
        pdf_backend="auto",          # GROBID when up, graceful text fallback (§7)
        min_interval_s=args.min_interval,
    )
    conn = corpus_mod.connect(cfg)

    scope = "n/a"
    # -- step 2: reprocess --------------------------------------------------- #
    if args.mode in ("cache", "fetch"):
        from litextract.pipeline import run_batch

        if args.mode == "cache":
            target = sorted(warm_dois(work_corpus, dois))
            scope = f"warm ({len(target)} cache-warm of {len(dois)})"
        else:
            target = dois
            scope = f"all ({len(dois)})"
        print(f"  reprocess scope: {scope}")
        reset_status(conn, target, Status.PENDING)

        csv_path = cfg.output_dir
        csv_path.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path / "pilin_input.csv"
        write_dois_csv(dois, csv_file, papers_df=papers_df)

        done_box = {"n": 0}

        def _prog(i, total, doi, res):
            done_box["n"] = i
            if i % 25 == 0 or i == total:
                print(f"    extract {i}/{total}  last={doi} ({res.status.value}, "
                      f"{res.n_structures} struct)")

        # Reprocessing does EXTRACTION only here; validation is a separate pass
        # below so it covers every structure, not just the reprocessed papers.
        run_batch(
            str(csv_file), cfg, conn,
            validate=False, do_datarefs=True, record_provenance=False,
            progress=_prog,
        )
        print(f"  reprocessed {done_box['n']} papers")

    # -- step 2b: organism/protein linking over the whole corpus (offline) --- #
    enriched = enrich_organisms(conn, args.collection)
    print(f"  organism/protein linking: filled {enriched} structures (from saved contexts)")

    # -- step 3: validate every structure ------------------------------------ #
    if args.validate:
        print("  validating accessions against source DBs (RCSB/UniProt/EMDB/ENA/NCBI) …")

        def _vprog(i, total, acc, verdict):
            if i % 10 == 0 or i == total:
                print(f"    validate {i}/{total}  last={acc} → {verdict}")

        vc = revalidate(conn, cfg, args.collection, progress=_vprog)
        print(f"  validated: {vc}")

    # -- step 4: report ------------------------------------------------------ #
    report = assemble_report(conn, args.collection, dois)

    prev_json = out_dir / f"test_{n - 1}.json"
    prev = None
    if prev_json.exists():
        try:
            prev = json.loads(prev_json.read_text())
        except Exception:
            prev = None

    # Exports (from the work corpus, scoped to the collection).
    struct_csv = out_dir / f"{name}_structures.csv"
    undep_csv = out_dir / f"{name}_undeposited.csv"
    nr_csv = out_dir / f"{name}_nr_sets.csv"
    corpus_mod.export_structures_csv(conn, struct_csv, collection=args.collection)
    corpus_mod.export_data_references_csv(conn, undep_csv, collection=args.collection)
    corpus_mod.export_nr_sets_csv(conn, nr_csv, collection=args.collection)

    meta = {
        "name": name,
        "prev_name": f"test_{n - 1}",
        "when": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "mode": args.mode,
        "scope": scope,
        "validate": args.validate,
        "live": args.live,
        "corpus": str(canonical),
        "isolated": isolated,
        "collection": args.collection,
        "duration_s": time.time() - t0,
        "artifacts": [str(p) for p in (
            out_dir / f"{name}.md", out_dir / f"{name}.json", struct_csv, undep_csv, nr_csv
        )],
    }
    report["meta"] = meta

    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2))
    (out_dir / f"{name}.md").write_text(render_markdown(report, meta, prev))
    conn.close()

    # -- cleanup ------------------------------------------------------------- #
    if isolated and not args.keep_work:
        shutil.rmtree(out_dir / f".work_{name}", ignore_errors=True)

    print(f"\n=== {name} report ===")
    print(render_markdown(report, meta, prev))
    print(f"\nWrote {out_dir / (name + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
