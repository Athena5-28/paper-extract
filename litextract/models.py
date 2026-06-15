"""litextract data contract — stdlib-only dataclasses and enums (§3).

Every stage speaks these types. This module imports **nothing** outside the
standard library (no ``requests`` / ``lxml`` / ``pandas``), so the offline core
(``normalise``, ``extract``, ``dedup``, ``ledger``, ``corpus``) can depend on the
contract without dragging in a network or native stack.

Two output units matter most: :class:`StructureEntity` (deposited, OUTPUT A) and
:class:`DataReference` (undeposited, OUTPUT B). ``paper_doi`` is the universal key
joining to the embedder map and to the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class Status(Enum):
    """Per-DOI position in the pipeline, persisted in the ledger (§11)."""

    PENDING = "pending"
    RESOLVED = "resolved"
    FETCHED = "fetched"
    NORMALISED = "normalised"
    EXTRACTED = "extracted"
    DONE = "done"
    FAILED = "failed"
    SKIPPED_DUPLICATE = "skipped_duplicate"


class ErrorClass(Enum):
    """Why a DOI leaked — the run report aggregates by *where* it failed (§11)."""

    RESOLUTION_FAILED = "resolution_failed"
    NO_OA_COPY = "no_oa_copy"
    PAYWALL_NO_ACCESS = "paywall_no_access"
    FETCH_HTTP_ERROR = "fetch_http_error"
    NORMALISE_MALFORMED = "normalise_malformed"
    NO_ACCESSIONS_FOUND = "no_accessions_found"
    ACCESSION_VALIDATION_FAILED = "accession_validation_failed"
    SEQUENCE_MISMATCH = "sequence_mismatch"


class Role(Enum):
    """Deposited-vs-cited role. Regex sets a first pass; the LLM refines later (§8)."""

    UNKNOWN = "unknown"
    DEPOSITED_CANDIDATE = "deposited_candidate"
    DEPOSITED = "deposited"
    CITED = "cited"


class AccessionType(Enum):
    """Type of a *deposited* accession found in article text (§8).

    A strict subset of :class:`RefType`: the kinds that name a single database
    record (no repository DOIs / GitHub repos, which only appear in §9).
    """

    PDB = "pdb"
    UNIPROT = "uniprot"
    EMDB = "emdb"
    ALPHAFOLD = "alphafold"
    GENBANK = "genbank"
    ENA = "ena"


class RefType(Enum):
    """§9 data-reference taxonomy — superset of :class:`AccessionType`."""

    PDB = "pdb"
    UNIPROT = "uniprot"
    EMDB = "emdb"
    ALPHAFOLD = "alphafold"
    GENBANK = "genbank"
    ENA = "ena"
    REPO_DOI = "repo_doi"
    GITHUB = "github"


class DataClass(Enum):
    """The "type" classifier for an undeposited datum (§9)."""

    FASTA_SEQUENCE = "fasta_sequence"
    PDB_CIF_COORDS = "pdb_cif_coords"
    TABULAR = "tabular"
    OTHER = "other"


class DocFormat(Enum):
    """Shape of the raw document a fetcher returned."""

    JATS_XML = "jats_xml"
    PUBLISHER_XML = "publisher_xml"
    HTML = "html"
    PDF = "pdf"


class RouteKind(Enum):
    """A way to obtain full text for a DOI, priority-ranked in :func:`resolve` (§5)."""

    EUROPEPMC_JATS = "europepmc_jats"
    BIORXIV_JATS = "biorxiv_jats"  # JATS via the bioRxiv API's jatsxml URL (no GROBID)
    UNPAYWALL_PDF = "unpaywall_pdf"
    UNPAYWALL_HTML = "unpaywall_html"
    CROSSREF_TDM = "crossref_tdm"
    BIORXIV_PDF = "biorxiv_pdf"
    PUBLISHER_TDM = "publisher_tdm"  # stubbed; gated on cfg.allow_paywalled (§19)


# Controlled vocabulary for ``Section.name`` (§7). Normalisers map raw headings
# onto these; anything unrecognised becomes ``"other"``.
SECTION_VOCAB: tuple[str, ...] = (
    "abstract",
    "introduction",
    "results",
    "methods",
    "discussion",
    "data_availability",
    "table",
    "figure",
    "other",
)


# --------------------------------------------------------------------------- #
# Document model (normalise → everything downstream)
# --------------------------------------------------------------------------- #


@dataclass
class Section:
    """One logical block of a paper. ``name`` is from :data:`SECTION_VOCAB`."""

    name: str
    raw_title: str | None
    text: str


@dataclass
class SuppLink:
    """A supplementary-material pointer harvested from JATS, no scraping (§7, §9).

    Sourced from ``<supplementary-material>`` / ``<media>`` ``xlink:href``.
    """

    href: str
    label: str | None = None  # e.g. "Supplementary Table 1"
    mimetype: str | None = None  # from mimetype/mime-subtype attrs, if present
    content_type: str | None = None  # JATS content-type attr, if present


@dataclass
class SectionedDoc:
    """Source-agnostic normalised document; every normaliser emits this (§7)."""

    doi: str
    format: DocFormat
    title: str | None = None
    sections: list[Section] = field(default_factory=list)
    supplementary: list[SuppLink] = field(default_factory=list)
    #: Which normaliser backend produced this doc — "jats", "grobid", "text",
    #: "html_text" — so a run can surface when GROBID fell back to text (§7).
    backend_used: str | None = None

    def full_text(self) -> str:
        """All section text joined with blank-line separators."""
        return "\n\n".join(s.text for s in self.sections if s.text)

    def section_text(self, name: str) -> str:
        """Concatenated text of every section with the given controlled-vocab name."""
        return "\n\n".join(s.text for s in self.sections if s.name == name and s.text)

    def has_section(self, name: str) -> bool:
        return any(s.name == name for s in self.sections)


# --------------------------------------------------------------------------- #
# Resolve / fetch
# --------------------------------------------------------------------------- #


@dataclass
class Route:
    """One priority-ranked way to fetch a DOI's full text (§5)."""

    kind: RouteKind
    url: str
    priority: int  # lower = preferred (EuropePMC JATS = 10 … bioRxiv PDF = 50)
    doc_format: DocFormat
    mimetype: str | None = None


@dataclass
class ResolvedSource:
    """DOI → source identity + ranked routes (§5)."""

    doi: str
    publisher: str | None = None
    is_oa: bool = False
    license: str | None = None
    is_biorxiv: bool = False
    is_preprint: bool = False
    routes: list[Route] = field(default_factory=list)
    is_preprint_of: str | None = None  # Crossref relation → dedup (§10)
    has_preprint: str | None = None
    title: str | None = None
    error: ErrorClass | None = None  # set when no usable route exists (e.g. NO_OA_COPY)

    def ranked_routes(self) -> list[Route]:
        """Routes sorted by ascending priority (most-preferred first)."""
        return sorted(self.routes, key=lambda r: r.priority)


@dataclass
class RawDocument:
    """Raw bytes returned by a fetcher, before normalisation (§6)."""

    doi: str
    content: bytes
    doc_format: DocFormat
    source_url: str
    route_kind: RouteKind | None = None
    mimetype: str | None = None


# --------------------------------------------------------------------------- #
# Extraction intermediates and outputs
# --------------------------------------------------------------------------- #


@dataclass
class AccessionHit:
    """A single regex hit + its provenance and cue state (§8).

    ``strong`` hits have a database cue (or deposition language) within the
    ±cue-window; ``weak`` hits are held for live-validation promotion.
    """

    accession: str
    type: AccessionType
    section: str
    context: str  # verbatim ±window snippet around the hit
    role: Role = Role.UNKNOWN
    has_cue: bool = False
    start: int = -1  # char offset within the section text (provenance)


@dataclass
class StructureEntity:
    """OUTPUT A — one row per (deposited accession, depositing paper) (§3).

    Depositor-only: a paper that *deposits* gets a row; papers that merely cite
    it are recorded in :attr:`cited_by`, never as new rows (§10, §14).
    """

    accession: str
    type: AccessionType
    paper_doi: str
    paper_title: str | None
    role: Role = Role.UNKNOWN
    sections: list[str] = field(default_factory=list)  # where it appeared
    contexts: list[str] = field(default_factory=list)  # verbatim snippets
    organism: str | None = None
    protein: str | None = None
    canonical_sequence: str | None = None
    validated: bool | None = None
    confidence: float | None = None  # §14 composite trust score
    cited_by: list[str] = field(default_factory=list)  # depositor-only: citers, not rows


@dataclass
class DataReference:
    """OUTPUT B — one row per undeposited datum (§9).

    ``paper_doi`` and ``paper_title`` are the two tracking handles, always set.
    """

    paper_doi: str
    paper_title: str | None
    ref_type: RefType
    data_class: DataClass
    accession_or_doi: str | None
    source_url: str
    origin_section: str  # e.g. data_availability | methods | supplementary
    retrieval: str  # supplement link | DataCite manifest | GitHub path
    file_path: str | None = None  # local cache path
    parsed_payload: str | None = None  # normalised payload (e.g. sequence)
    confidence: float | None = None
