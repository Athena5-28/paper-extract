"""Command-line entry point (§16, §18).

Reads the embedder CSV (the sole data source, §4), runs the resumable per-DOI
pipeline, and writes ``structures.csv`` + ``undeposited.csv`` + ``run_report.json``
into the output directory. ``--email`` is required (Crossref / Unpaywall /
Europe PMC rate-limit anonymous traffic, §18). Re-runs resume from the corpus.

    python -m litextract.cli papers.csv --email you@exeter.ac.uk --output output --limit 25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="litextract",
        description="Extract deposited accessions + undeposited data from an "
        "embedder CSV of DOIs into an accumulating corpus (§1).",
    )
    p.add_argument("csv", help="embedder export CSV (paper_id=DOI, …) — the sole data source (§4)")
    p.add_argument("--email", required=True, help="contact email (required by Crossref/Unpaywall/Europe PMC, §18)")
    p.add_argument("--output", default="output", help="output dir for the CSV exports + run_report.json")
    p.add_argument("--corpus", default=None, help="shared corpus dir: fetch cache + SQLite store (§6, §11); default $LITEXTRACT_CORPUS_DIR or ./corpus")
    p.add_argument("--collection", default="global", help="collection tag for this run (§11)")
    p.add_argument("--limit", type=int, default=None, help="process at most N DOIs")
    p.add_argument("--min-interval", type=float, default=1.0, help="per-host min seconds between requests (§6)")
    p.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout seconds")
    p.add_argument("--no-validate", action="store_true", help="skip live accession validation (fully offline, §8)")
    p.add_argument("--no-datarefs", action="store_true", help="skip the undeposited (B/C) sub-pipeline (§9)")
    p.add_argument("--use-llm", action="store_true", help="refine deposited-vs-cited with the LLM classifier (needs ANTHROPIC_API_KEY, §19)")
    p.add_argument("--allow-paywalled", action="store_true", help="enable the (stubbed) publisher-TDM route (§19)")
    p.add_argument("--pdf-backend", default=None, help="GROBID/Docling backend for PDF normalisation (§7)")
    p.add_argument("--html-backend", default=None, help="backend for HTML normalisation (§7)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Import here so `python -m litextract.cli --help` stays fast and the import
    # surface (which pulls requests via pipeline) is paid only on a real run.
    from .config import Config
    from .corpus import connect
    from .ledger import render_report
    from .pipeline import run_batch

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"error: CSV not found: {csv_path}", file=sys.stderr)
        return 2

    try:
        cfg = Config(
            email=args.email,
            output_dir=Path(args.output),
            corpus_dir=Path(args.corpus) if args.corpus else None,
            collection=args.collection,
            limit=args.limit,
            min_interval_s=args.min_interval,
            timeout_s=args.timeout,
            allow_paywalled=args.allow_paywalled,
            pdf_backend=args.pdf_backend,
            html_backend=args.html_backend,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    conn = connect(cfg)
    report = run_batch(
        csv_path,
        cfg,
        conn,
        limit=args.limit,
        validate=not args.no_validate,
        do_datarefs=not args.no_datarefs,
        use_llm=args.use_llm,
    )

    # Persist the machine-readable report next to the CSV exports.
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = cfg.output_dir / "run_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    conn.close()

    # Human-readable summary to stdout.
    print(render_report(report))
    exports = report.get("exports", {})
    print()
    print(f"structures.csv : {exports.get('structures_rows', 0)} rows -> {exports.get('structures_csv')}")
    print(f"undeposited.csv: {exports.get('undeposited_rows', 0)} rows -> {exports.get('undeposited_csv')}")
    print(f"run_report.json: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
