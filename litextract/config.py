"""Runtime configuration (§6, §18).

Holds the contact email (Crossref / Unpaywall / Europe PMC rate-limit anonymous
traffic), filesystem paths, rate-limit / retry knobs, the cue window, dedup
thresholds, scope flags, and optional backend handles. Network-free.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_USER_AGENT = "litextract/0.1 (structural-biology data extractor)"

#: Env var naming the single shared corpus folder (§11). Both litextract and the
#: embedder honour it so the two programmes read/write ONE DOI-keyed store. When
#: unset, the corpus defaults to ``./corpus`` (relative to the working dir, §17).
ENV_CORPUS_DIR = "LITEXTRACT_CORPUS_DIR"


def _default_corpus_dir() -> Path:
    """The designated corpus folder: ``$LITEXTRACT_CORPUS_DIR`` or ``./corpus`` (§11)."""
    return Path(os.environ.get(ENV_CORPUS_DIR, "corpus"))


@dataclass
class Config:
    """All tunable knobs for a run. ``email`` is required (§18)."""

    email: str
    output_dir: Path = Path("output")
    # The shared store: fetch cache + the one SQLite corpus both programmes use.
    # Defaults to $LITEXTRACT_CORPUS_DIR (else ./corpus); None resolves the same.
    corpus_dir: Path | None = field(default_factory=_default_corpus_dir)

    # Network politeness (§6, §15): the dominating cost is the per-host floor.
    min_interval_s: float = 1.0
    timeout_s: float = 30.0
    max_retries: int = 3
    user_agent: str = DEFAULT_USER_AGENT

    # Extraction (§8): cue must fall within ±cue_window chars of a candidate.
    cue_window: int = 140

    # Dedup (§10): preprint↔published fuzzy fallback thresholds.
    title_threshold: float = 0.90
    author_threshold: float = 0.30

    # Normalise backends (§7): None → PDF/HTML normalisation raises explicitly.
    # PDF: "grobid" (clean TEI sections, needs a server), "text" (no-server pypdf
    # fallback), or "auto" (GROBID when reachable, else gracefully fall back to
    # text — recommended when a GROBID server may or may not be up).
    pdf_backend: str | None = None
    html_backend: str | None = None
    grobid_url: str | None = None  # GROBID server (else $GROBID_URL / localhost:8070)

    # Scope flags (§19).
    allow_paywalled: bool = False  # future switch for sanctioned publisher TDM

    # Deferred LLM classifier (§18): degrades to regex role without a key.
    anthropic_api_key: str | None = None
    llm_model: str = "claude-opus-4-8"

    # Optional GitHub token (§9): lifts the 60 req/hr unauthenticated contents-API
    # limit to 5000/hr for the undeposited (B/C) GitHub fetches.
    github_token: str | None = None

    # Batch limit (CLI --limit).
    limit: int | None = None

    # Collection tag for the corpus (§11): default keeps projects from silting.
    collection: str = "global"

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.corpus_dir = (
            Path(self.corpus_dir) if self.corpus_dir is not None else _default_corpus_dir()
        )
        if not self.email or "@" not in self.email:
            raise ValueError(
                "Config.email is required and must be a valid address "
                "(Crossref / Unpaywall / Europe PMC rate-limit anonymous traffic)."
            )
        if self.anthropic_api_key is None:
            self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
        if self.github_token is None:
            self.github_token = os.environ.get("GITHUB_TOKEN")

    # -- derived paths --------------------------------------------------- #

    @property
    def cache_dir(self) -> Path:
        """Where fetched raw blobs land (§6). Cache is also the fixture store."""
        return self.corpus_dir

    @property
    def db_path(self) -> Path:
        """The single SQLite corpus file (§11)."""
        return self.corpus_dir / "litextract.sqlite"

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_dir.mkdir(parents=True, exist_ok=True)

    @property
    def crossref_mailto(self) -> str:
        return self.email

    @property
    def http_headers(self) -> dict[str, str]:
        return {"User-Agent": f"{self.user_agent} mailto:{self.email}"}
