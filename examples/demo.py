"""Self-contained, offline demo of the litextract CLI (no network, no email needed).

litextract has no GUI — it is a Streamlit-free library whose only entrypoint is the
CLI (§2). This script lets you *see the programme run* end-to-end without any live
API call: it seeds the §6 fetch cache with the golden JATS fixture for one DOI, then
invokes the real CLI, which resolves nothing (the raw doc is already cached, §11),
normalises → extracts → writes the corpus, and prints the run report + CSV exports.

    python examples/demo.py

For a real run against your own embedder CSV (this DOES hit the network):

    python -m litextract.cli papers.csv --email you@example.com --output output --limit 25
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from litextract.cli import main  # noqa: E402
from litextract.config import Config  # noqa: E402
from litextract.fetch import cache_key, write_cache  # noqa: E402
from litextract.models import DocFormat  # noqa: E402

DOI = "10.1101/2024.01.02.552285"
DEMO = ROOT / "examples" / "_demo_run"
CORPUS = DEMO / "corpus"
OUTPUT = DEMO / "output"
CSV = ROOT / "examples" / "sample_papers.csv"
FIXTURE = ROOT / "tests" / "fixtures" / "sample_jats.xml"


def seed_cache() -> None:
    """Drop the fixture JATS into the fetch cache so the run needs zero network."""
    Config(email="demo@example.com", corpus_dir=CORPUS).ensure_dirs()
    write_cache(
        CORPUS,
        cache_key(DOI),
        FIXTURE.read_bytes(),
        {
            "doi": DOI,
            "doc_format": DocFormat.JATS_XML.value,
            "source_url": "file://fixture",
            "route_kind": None,
            "mimetype": "application/xml",
        },
    )


if __name__ == "__main__":
    seed_cache()
    print(f"(seeded cache for {DOI}; running the CLI fully offline)\n")
    code = main(
        [
            str(CSV),
            "--email", "demo@example.com",
            "--corpus", str(CORPUS),
            "--output", str(OUTPUT),
            "--no-validate",   # skip live existence checks → fully offline
            "--no-datarefs",   # skip §9 B/C fetch (would hit the network) for a clean offline demo
        ]
    )
    print(f"\noutputs written under: {OUTPUT}")
    raise SystemExit(code)
