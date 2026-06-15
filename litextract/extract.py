"""Regex-first accession extraction + cue-gating + live validation (§8, §14).

Accessions are highly regular strings, so a rules pass *finds* them more cheaply
and reliably than an LLM (§8). This module:

  * compiles typed accession patterns (PDB / UniProtKB / EMDB / AlphaFold DB /
    GenBank / ENA), case-sensitively where the grammar demands it;
  * **cue-gates** every candidate — a hit is *strong* only when a database cue
    or deposition language falls within ±``cue_window`` chars; otherwise it is a
    *weak* candidate held for live-validation promotion (§8);
  * carries full provenance on each hit (section + verbatim context + offset);
  * collapses hits into :class:`StructureEntity` rows and scores a §14 composite
    ``confidence`` (cue strength + section weight + validated bonus);
  * validates by existence with a **lazy** ``import requests`` inside each
    function, so the module stays network-free at import time (§8, §14).

PRESERVED FIXES (§14): the deposit **stem** regex (``deposit\\w*``, since
``\\bdeposit\\b`` never matches "deposited"); deposition language counts as a cue
for any type (so "deposited as 8ABC" is strong); cue-gating keeps a bare **year**
(2021) and other bare tokens (6789) OUT of strong hits; the lazy ``requests``
import. This module imports no network library at module top.
"""

from __future__ import annotations

import re

from .models import (
    AccessionHit,
    AccessionType,
    Role,
    SectionedDoc,
    StructureEntity,
)

# --------------------------------------------------------------------------- #
# Accession patterns (§8)
# --------------------------------------------------------------------------- #
# Compile case-sensitively where the grammar demands a fixed case. PDB is
# matched case-insensitively (IDs are conventionally upper but appear lower in
# prose), but the structured grammars (UniProt, EMDB, AlphaFold, GenBank, ENA)
# are anchored to their canonical case so a stray lowercase token is not a hit.

# Classic 4-char PDB: first char 1-9, then 3 alphanumerics. \b-anchored so a
# bare year/token of the same shape is still *matched* here but excluded from
# strong hits by cue-gating below (§8, §14).
_PDB_RE = re.compile(r"\b[1-9][A-Za-z0-9]{3}\b")

# Official UniProtKB accession grammar (§8).
_UNIPROT_RE = re.compile(
    r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})\b"
)

# EMDB: EMD-#### or EMD-##### (§8).
_EMDB_RE = re.compile(r"\bEMD-\d{4,5}\b")

# AlphaFold DB: AF-<UniProt-ish>-F<frag> (§8).
_ALPHAFOLD_RE = re.compile(r"\bAF-[A-Z0-9]+-F\d+\b")

# GenBank accession grammars (§8): nucleotide (1 letter + 5 digits, or 2 letters
# + 6 digits) and protein (3 letters + 5 digits). Anchored upper-case.
_GENBANK_RE = re.compile(
    r"\b([A-Z]\d{5}|[A-Z]{2}\d{6}|[A-Z]{3}\d{5})(\.\d+)?\b"
)

# ENA accession grammar (§8): assembly/study/run-style prefixed accessions and
# sequence accessions (1-2 letters + 5-6 digits, with optional version).
_ENA_RE = re.compile(
    r"\b((?:[ESD]R[RSXPZ]|PRJ[EDN][A-Z]|SAM[EDN][A-Z]?|GCA_)\d{4,}"
    r"|[A-Z]{2}\d{6}|[A-Z]{4}\d{8,})(\.\d+)?\b"
)

# Type → compiled pattern, in extraction priority order. More-specific typed
# patterns (EMDB / AlphaFold) come before the loose PDB shape so a token they
# claim is not also mis-typed as PDB. Each entry: (type, regex).
_PATTERNS: tuple[tuple[AccessionType, re.Pattern[str]], ...] = (
    (AccessionType.ALPHAFOLD, _ALPHAFOLD_RE),
    (AccessionType.EMDB, _EMDB_RE),
    (AccessionType.UNIPROT, _UNIPROT_RE),
    (AccessionType.GENBANK, _GENBANK_RE),
    (AccessionType.ENA, _ENA_RE),
    (AccessionType.PDB, _PDB_RE),
)

# --------------------------------------------------------------------------- #
# Cue vocabularies (§8, §14)
# --------------------------------------------------------------------------- #
# Deposition language counts as a cue for ANY type (§14): "deposited as 8ABC" is
# strong. The deposit STEM (deposit\w*) is the preserved fix — \bdeposit\b never
# matches "deposited". 'accession code' / 'under accession' are explicit phrases.
_DEPOSITION_RE = re.compile(
    r"deposit\w*|accession code|under accession|accession (?:number|no\.?|id)",
    re.IGNORECASE,
)

# Type-specific database cues (§8).
_PDB_CUE_RE = re.compile(
    r"pdb|protein data bank|rcsb|pdbe|emdb|accession", re.IGNORECASE
)
_UNIPROT_CUE_RE = re.compile(
    r"uniprot|swiss-prot|uniprotkb|trembl", re.IGNORECASE
)
_EMDB_CUE_RE = re.compile(
    r"emdb|emd-|electron microscopy data bank|cryo-?em", re.IGNORECASE
)
_ALPHAFOLD_CUE_RE = re.compile(
    r"alphafold|alpha\s*fold|predicted (?:model|structure)", re.IGNORECASE
)
_GENBANK_CUE_RE = re.compile(
    r"genbank|ncbi|nucleotide", re.IGNORECASE
)
_ENA_CUE_RE = re.compile(
    r"\bena\b|european nucleotide archive|ebi|bioproject", re.IGNORECASE
)
# NOTE: the bare word "accession" is a PDB-only cue (§8 line 243). For the other
# types the cross-type deposition signal comes from _DEPOSITION_RE
# ("accession code | under accession | accession number/no/id"), not a bare
# "accession" — otherwise any GenBank-shaped token near the word "accession"
# would falsely strengthen.

# Type → its database cue pattern. Deposition language (above) is checked for
# every type in addition to these (§14).
_TYPE_CUES: dict[AccessionType, re.Pattern[str]] = {
    AccessionType.PDB: _PDB_CUE_RE,
    AccessionType.UNIPROT: _UNIPROT_CUE_RE,
    AccessionType.EMDB: _EMDB_CUE_RE,
    AccessionType.ALPHAFOLD: _ALPHAFOLD_CUE_RE,
    AccessionType.GENBANK: _GENBANK_CUE_RE,
    AccessionType.ENA: _ENA_CUE_RE,
}


# --------------------------------------------------------------------------- #
# Organism / protein linking — key-free heuristic (§2 step 2, §8)
# --------------------------------------------------------------------------- #
# Populates the long-empty StructureEntity.organism / .protein fields from the
# verbatim ±window contexts already captured per hit — no network, no API key.
# Conservative by design (fill-blank, gated): the LLM classifier (§19) later
# fills whatever this misses. The point is that even a fully offline run yields
# *some* organism/protein signal instead of always-NULL columns.

# Genus allowlist keeps the open binomial regex from tagging any "Capitalised
# lowercase" pair (e.g. "Figure shows") as a species. Common structural-biology
# / microbiology model organisms; lowercase for case-insensitive compare.
_KNOWN_GENERA: frozenset[str] = frozenset({
    "homo", "escherichia", "saccharomyces", "schizosaccharomyces", "mus", "rattus",
    "drosophila", "caenorhabditis", "arabidopsis", "bacillus", "pseudomonas",
    "mycobacterium", "mycobacteroides", "staphylococcus", "streptococcus", "salmonella",
    "vibrio", "neisseria", "helicobacter", "thermus", "pyrococcus", "thermococcus",
    "methanococcus", "methanocaldococcus", "danio", "xenopus", "gallus", "bos", "sus",
    "plasmodium", "trypanosoma", "leishmania", "klebsiella", "acinetobacter",
    "clostridium", "clostridioides", "listeria", "legionella", "campylobacter",
    "chlamydia", "borrelia", "treponema", "haemophilus", "yersinia", "shigella",
    "enterococcus", "lactococcus", "lactobacillus", "corynebacterium", "synechocystis",
    "synechococcus", "chlamydomonas", "dictyostelium", "candida", "aspergillus",
    "geobacter", "shewanella", "caulobacter", "agrobacterium", "rhizobium",
    "sinorhizobium", "francisella", "burkholderia", "ralstonia", "sulfolobus",
    "saccharolobus", "halobacterium", "myxococcus", "deinococcus", "thermotoga",
    "aquifex", "porphyromonas", "bacteroides", "fusobacterium", "moraxella",
    "stenotrophomonas", "proteus", "serratia", "enterobacter", "azospirillum",
})

# Open genus-species binomial (optionally "subsp./sp./str. X"); gated by genus.
_BINOMIAL_RE = re.compile(
    r"\b([A-Z][a-z]{2,})\s+([a-z]{3,})\b"
)

# Unambiguous abbreviations + common names → canonical binomial. Order: longest
# / most specific first. Kept small and high-precision on purpose.
_ORGANISM_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bE\.\s*coli\b"), "Escherichia coli"),
    (re.compile(r"\bS\.\s*cerevisiae\b"), "Saccharomyces cerevisiae"),
    (re.compile(r"\bS\.\s*pombe\b"), "Schizosaccharomyces pombe"),
    (re.compile(r"\bS\.\s*aureus\b"), "Staphylococcus aureus"),
    (re.compile(r"\bP\.\s*aeruginosa\b"), "Pseudomonas aeruginosa"),
    (re.compile(r"\bM\.\s*tuberculosis\b"), "Mycobacterium tuberculosis"),
    (re.compile(r"\bN\.\s*gonorrhoeae\b"), "Neisseria gonorrhoeae"),
    (re.compile(r"\bN\.\s*meningitidis\b"), "Neisseria meningitidis"),
    (re.compile(r"\bC\.\s*elegans\b"), "Caenorhabditis elegans"),
    (re.compile(r"\bD\.\s*melanogaster\b"), "Drosophila melanogaster"),
    (re.compile(r"\bA\.\s*thaliana\b"), "Arabidopsis thaliana"),
    (re.compile(r"\bV\.\s*cholerae\b"), "Vibrio cholerae"),
    (re.compile(r"\bzebrafish\b", re.IGNORECASE), "Danio rerio"),
    (re.compile(r"\bmurine\b", re.IGNORECASE), "Mus musculus"),
)

# Protein/macromolecule name: the phrase a structure/map/model is "of". Capped
# short and trimmed of trailing function words; best-effort baseline only.
_PROTEIN_OF_RE = re.compile(
    r"(?:structure|structures|model|coordinates|map|reconstruction|complex)\s+of\s+"
    r"(?:the\s+|a\s+|an\s+)?"
    r"([A-Za-z0-9][\w\-]*(?:\s+[\w\-]+){0,4})",
    re.IGNORECASE,
)
_PROTEIN_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "its", "their", "our",
    "and", "or", "of", "to", "in", "at", "with", "by", "from",
})

# Words that end the noun phrase mid-capture ("X is deposited" → name is "X").
# Note: prepositions like "of"/"from" are deliberately NOT here — they can sit
# inside a real name ("periplasmic domain of OutG").
_PROTEIN_BOUNDARY: frozenset[str] = frozenset({
    "is", "was", "were", "are", "be", "been", "has", "have", "had", "will",
    "would", "deposited", "available", "reported", "described", "shown",
    "solved", "determined", "revealed", "obtained", "presented", "that",
    "which", "we", "this", "these", "those",
})


def _clean_protein_phrase(phrase: str) -> str | None:
    """Trim a captured protein phrase down to a plausible name, or ``None``."""
    raw = phrase.strip().split()
    words: list[str] = []
    for i, w in enumerate(raw):
        lw = w.lower().strip(".,;:()")
        if i > 0 and lw in _PROTEIN_BOUNDARY:
            break  # clause boundary → the name ended before this word
        words.append(w)
    # Drop trailing function words ("the X protein of" → "the X protein").
    while words and words[-1].lower().strip(".,;:()") in _PROTEIN_STOPWORDS:
        words.pop()
    if not words or all(w.lower().strip(".,;:()") in _PROTEIN_STOPWORDS for w in words):
        return None
    name = " ".join(words).strip(".,;:()")
    if len(name) < 3 or len(name) > 60:
        return None
    return name


def detect_organism(text: str) -> str | None:
    """Best-effort source organism from free text (§2). ``None`` if not found."""
    if not text:
        return None
    for pat, canonical in _ORGANISM_ALIASES:
        if pat.search(text):
            return canonical
    for m in _BINOMIAL_RE.finditer(text):
        if m.group(1).lower() in _KNOWN_GENERA:
            return f"{m.group(1)} {m.group(2)}"
    return None


def detect_protein(text: str) -> str | None:
    """Best-effort macromolecule name from free text (§2). ``None`` if not found."""
    if not text:
        return None
    m = _PROTEIN_OF_RE.search(text)
    if m:
        return _clean_protein_phrase(m.group(1))
    return None


def enrich_organism_protein(entities: list[StructureEntity]) -> None:
    """Fill blank ``organism`` / ``protein`` on each entity from its contexts (§2).

    Fill-blank only (never clobbers a value the LLM or a prior run set). Runs on
    the always-executed path so even a no-key, no-LLM run populates the columns.
    """
    for e in entities:
        if e.organism and e.protein:
            continue
        blob = " ".join(e.contexts) if e.contexts else ""
        if not blob:
            continue
        if not e.organism:
            org = detect_organism(blob)
            if org:
                e.organism = org
        if not e.protein:
            prot = detect_protein(blob)
            if prot:
                e.protein = prot


# --------------------------------------------------------------------------- #
# Core extraction (§8)
# --------------------------------------------------------------------------- #


def find_in_text(
    text: str, section: str = "other", cue_window: int = 140
) -> tuple[list[AccessionHit], list[AccessionHit]]:
    """Find typed accessions in one block of text, cue-gated (§8).

    Returns ``(strong, weak)``. A candidate is STRONG when a database cue (for
    its type) OR deposition language falls within ±``cue_window`` chars of the
    hit; otherwise it is WEAK (held for live-validation promotion, not trusted).
    Each hit carries ``.section`` provenance, the ±window ``.context`` snippet,
    and the ``.start`` char offset.

    De-dup is by ``(type, accession, start)`` so the same token claimed by two
    overlapping patterns is recorded once under its most-specific type.
    """
    strong: list[AccessionHit] = []
    weak: list[AccessionHit] = []
    if not text:
        return strong, weak

    # Track spans already claimed by a more-specific pattern so the loose PDB
    # shape does not re-claim an EMDB/AlphaFold token, etc.
    claimed: set[tuple[int, int]] = set()

    for atype, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            span = (m.start(), m.end())
            if span in claimed or _overlaps(span, claimed):
                continue
            claimed.add(span)

            accession = m.group(0)
            start = m.start()
            lo = max(0, start - cue_window)
            hi = min(len(text), m.end() + cue_window)
            context = text[lo:hi]

            # Cue test: type-specific database cue OR deposition language (§8/§14).
            type_cue = _TYPE_CUES[atype]
            has_dep = bool(_DEPOSITION_RE.search(context))
            has_cue = has_dep or bool(type_cue.search(context))

            # PRESERVED FIX (§14): a bare 4-digit token (a year like 2021, a
            # number like 6789) is never a *trusted* PDB hit, no matter what cue
            # sits nearby — hold it as weak for live-validation promotion only.
            # Real PDB IDs always contain a letter; a genuine all-numeric ID
            # would still be recovered via the validation path.
            if atype is AccessionType.PDB and accession.isdigit():
                has_cue = False

            # Deposition heuristic: deposition language pre-labels the role (§8).
            role = Role.DEPOSITED_CANDIDATE if has_dep else Role.UNKNOWN

            hit = AccessionHit(
                accession=accession,
                type=atype,
                section=section,
                context=context,
                role=role,
                has_cue=has_cue,
                start=start,
            )
            (strong if has_cue else weak).append(hit)

    return strong, weak


def _overlaps(span: tuple[int, int], claimed: set[tuple[int, int]]) -> bool:
    """True if ``span`` overlaps any already-claimed span."""
    s, e = span
    for cs, ce in claimed:
        if s < ce and cs < e:
            return True
    return False


def extract_accessions(
    doc: SectionedDoc, require_cue: bool = True, cue_window: int = 140
) -> tuple[list[AccessionHit], list[AccessionHit]]:
    """Extract accessions from every section of ``doc`` (§8).

    Iterates per :class:`Section` so each hit's ``.section`` provenance is the
    section's controlled-vocab name. Returns ``(strong, weak)``. ``require_cue``
    is kept for API symmetry with the design signature; cue-gating always runs,
    and when ``require_cue`` is ``False`` weak (uncued) hits are promoted into the
    strong list so callers can opt into the un-gated set.
    """
    strong: list[AccessionHit] = []
    weak: list[AccessionHit] = []

    for sec in doc.sections:
        s, w = find_in_text(sec.text, section=sec.name, cue_window=cue_window)
        strong.extend(s)
        weak.extend(w)

    if not require_cue:
        # Un-gated mode: treat every candidate as trusted (§8).
        strong = strong + weak
        weak = []

    return strong, weak


# --------------------------------------------------------------------------- #
# Entity assembly (§3, §8, §10, §14)
# --------------------------------------------------------------------------- #


def build_structure_entities(
    hits: list[AccessionHit], doi: str, title: str | None
) -> list[StructureEntity]:
    """Collapse hits into one :class:`StructureEntity` per ``(accession, type)`` (§3).

    Unions the contributing sections and contexts. ``role`` is
    ``DEPOSITED_CANDIDATE`` if ANY contributing hit carried deposition language
    (role pre-labelled in :func:`find_in_text`), else ``UNKNOWN`` (§8, §14).
    Order is stable in first-seen order.
    """
    entities: dict[tuple[str, AccessionType], StructureEntity] = {}
    order: list[tuple[str, AccessionType]] = []

    for hit in hits:
        key = (hit.accession, hit.type)
        ent = entities.get(key)
        if ent is None:
            ent = StructureEntity(
                accession=hit.accession,
                type=hit.type,
                paper_doi=doi,
                paper_title=title,
                role=Role.UNKNOWN,
            )
            entities[key] = ent
            order.append(key)

        # Union sections + contexts (preserve order, drop dups).
        if hit.section not in ent.sections:
            ent.sections.append(hit.section)
        if hit.context not in ent.contexts:
            ent.contexts.append(hit.context)

        # Any deposition-flagged contributing hit promotes the role (§14).
        if hit.role is Role.DEPOSITED_CANDIDATE:
            ent.role = Role.DEPOSITED_CANDIDATE

    result = [entities[k] for k in order]
    # Key-free organism/protein linking from the captured contexts (§2): always
    # runs (no network/key), fill-blank; the LLM step later refines/fills gaps.
    enrich_organism_protein(result)
    return result


# --------------------------------------------------------------------------- #
# Confidence scoring (§14)
# --------------------------------------------------------------------------- #
# §14 composite: cue strength + section weight (Methods/DAS high, intro low) +
# live-validated bonus, collapsed to one score in [0,1] so the corpus is
# filterable by trust. (Regex/LLM agreement is the deferred LLM input.)

# Section weights (§14): data_availability + methods high; introduction low.
_SECTION_WEIGHT: dict[str, float] = {
    "data_availability": 0.30,
    "methods": 0.28,
    "table": 0.20,
    "results": 0.18,
    "figure": 0.15,
    "abstract": 0.12,
    "discussion": 0.10,
    "introduction": 0.05,
    "other": 0.08,
}


def score_confidence(entity: StructureEntity) -> float:
    """Compute and set the §14 composite ``confidence`` in [0,1].

    Components:
      * **cue/deposition strength** — a deposition-flagged role is the strongest
        textual signal; otherwise a baseline for having been extracted at all;
      * **section weight** — the best (highest-weight) contributing section
        (Methods / data_availability high, introduction low);
      * **validated bonus** — a live existence check that returned ``True``.

    The result is clamped to [0,1], stored on ``entity.confidence``, and returned.
    """
    # Cue / deposition strength (§14).
    if entity.role is Role.DEPOSITED_CANDIDATE or entity.role is Role.DEPOSITED:
        cue_strength = 0.45
    else:
        cue_strength = 0.25

    # Section weight: take the strongest contributing section (§14).
    section_weight = 0.0
    for name in entity.sections:
        section_weight = max(section_weight, _SECTION_WEIGHT.get(name, 0.08))

    # Validated bonus (§8, §14): True → bonus; False → penalty; None → neutral.
    if entity.validated is True:
        validated_bonus = 0.25
    elif entity.validated is False:
        validated_bonus = -0.40
    else:
        validated_bonus = 0.0

    score = cue_strength + section_weight + validated_bonus
    score = max(0.0, min(1.0, score))
    entity.confidence = score
    return score


# --------------------------------------------------------------------------- #
# Live validation — lazy ``requests`` (§8, §14)
# --------------------------------------------------------------------------- #
# Each validator imports requests INSIDE the function so the module stays
# network-free at import. Return: True (exists), False (404 → likely typo /
# hallucination → ACCESSION_VALIDATION_FAILED), None (network/other error —
# never crash, never block; §8 "never crash from a failed live request").


def validate_pdb(accession, cfg=None, timeout: float = 30) -> bool | None:
    """Existence-check a PDB ID against RCSB (§8). True / False / None."""
    import requests  # lazy (§8, §14)

    url = f"https://data.rcsb.org/rest/v1/core/entry/{accession.upper()}"
    try:
        resp = requests.get(
            url, timeout=_timeout(cfg, timeout), headers=_headers(cfg)
        )
    except Exception:
        return None  # network error → unknown (§8)
    if resp.status_code == 404:
        return False
    if resp.ok:
        return True
    return None


def validate_uniprot(accession, cfg=None, timeout: float = 30) -> bool | None:
    """Existence-check a UniProtKB accession against UniProt REST (§8)."""
    import requests  # lazy (§8, §14)

    url = f"https://rest.uniprot.org/uniprotkb/{accession.upper()}.json"
    try:
        resp = requests.get(
            url, timeout=_timeout(cfg, timeout), headers=_headers(cfg)
        )
    except Exception:
        return None
    if resp.status_code == 404:
        return False
    if resp.ok:
        return True
    return None


def validate_emdb(accession, cfg=None, timeout: float = 30) -> bool | None:
    """Existence-check an EMDB accession against the EMDB/PDBe API (§8)."""
    import requests  # lazy (§8, §14)

    # EMDB API expects the EMD-#### form. The entry endpoint is
    # /emdb/api/entry/{EMD-id}; the older /entry/summary/{id} path now 404s for
    # every entry (a stale-endpoint bug surfaced by the 704 Pilin run, where it
    # wrongly marked all real EMDB entries invalid).
    emid = accession.upper()
    if not emid.startswith("EMD-"):
        emid = f"EMD-{emid}"
    url = f"https://www.ebi.ac.uk/emdb/api/entry/{emid}"
    try:
        resp = requests.get(
            url, timeout=_timeout(cfg, timeout), headers=_headers(cfg)
        )
    except Exception:
        return None
    if resp.status_code == 404:
        return False
    if resp.ok:
        return True
    return None


def validate_ena(accession, cfg=None, timeout: float = 30) -> bool | None:
    """Existence-check an ENA/INSDC accession via the ENA browser summary API (§8).

    Unlike the PDB/UniProt/EMDB 404 contract, ENA does NOT 404 on a miss: a
    well-formed-but-unknown accession returns **400** (treated as a confident
    miss → ``False``), a malformed one also 400s, and a *server* error returns
    **500** — ambiguous between "no such record" and a transient outage, so 500
    stays ``None`` (unknown) to avoid penalising a real accession during an ENA
    hiccup. A 200 carries a ``summaries`` array for a real record. The summary
    endpoint accepts every ENA family the grammar yields (run/experiment/sample,
    ``PRJ*`` BioProject, ``SAM*`` BioSample, ``GCA_`` assembly, sequence acc).
    """
    import requests  # lazy (§8, §14)

    acc = accession.strip().upper()
    url = f"https://www.ebi.ac.uk/ena/browser/api/summary/{acc}"
    try:
        resp = requests.get(
            url, timeout=_timeout(cfg, timeout), headers=_headers(cfg)
        )
    except Exception:
        return None  # network error → unknown (§8)
    if resp.ok:  # 200 → summaries present for a real accession
        try:
            return bool(resp.json().get("summaries"))
        except Exception:
            return True  # 200 but unparseable body → exists, never crash
    if resp.status_code == 400:
        return False  # well-formed-but-unknown / malformed → confident miss
    return None  # 500 (server error vs miss is ambiguous) / other → unknown


def validate_genbank(accession, cfg=None, timeout: float = 30) -> bool | None:
    """Existence-check a GenBank/NCBI accession via E-utilities ``esummary`` (§8).

    NCBI E-utilities ALWAYS returns HTTP 200, even for a miss, so the status code
    is useless and we must parse the body: a hit yields a non-empty
    ``result.uids``; a miss yields ``200`` with empty ``uids`` plus a top-level
    ``error``. The GenBank grammar matches both protein (3 letters + 5 digits →
    ``db=protein``) and nucleotide (else ``db=nuccore``) shapes, so we try the
    likely db first and fall back to the other. ``saw_response`` gates the
    confident ``False`` so a transient network failure stays ``None``.
    """
    import requests  # lazy (§8, §14)

    acc = accession.strip()
    base = acc.split(".")[0]  # drop a trailing .version before lookup
    dbs = ("protein", "nuccore") if re.fullmatch(r"[A-Z]{3}\d{5}", base) else (
        "nuccore", "protein"
    )
    email = getattr(cfg, "email", None)
    courtesy = f"&tool=litextract&email={email}" if email else ""
    saw_response = False
    for db in dbs:
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db={db}&id={acc}&retmode=json{courtesy}"
        )
        try:
            resp = requests.get(
                url, timeout=_timeout(cfg, timeout), headers=_headers(cfg)
            )
        except Exception:
            continue
        if not resp.ok:
            continue
        saw_response = True
        try:
            uids = resp.json().get("result", {}).get("uids") or []
        except Exception:
            continue
        if uids:
            return True
    # At least one clean 200 and no db returned a uid → genuine miss.
    return False if saw_response else None


def validate_accession(
    accession, type: AccessionType, cfg=None
) -> bool | None:
    """Dispatch to the right validator by :class:`AccessionType` (§8).

    Only AlphaFold lacks a live existence backend in this milestone and returns
    ``None`` (unknown); every other family validates by existence, never crashing.
    """
    if type is AccessionType.PDB:
        return validate_pdb(accession, cfg=cfg)
    if type is AccessionType.UNIPROT:
        return validate_uniprot(accession, cfg=cfg)
    if type is AccessionType.EMDB:
        return validate_emdb(accession, cfg=cfg)
    if type is AccessionType.ENA:
        return validate_ena(accession, cfg=cfg)
    if type is AccessionType.GENBANK:
        return validate_genbank(accession, cfg=cfg)
    # AlphaFold: no live existence backend wired yet → unknown (§8).
    return None


def fetch_canonical_sequence(
    accession, type: AccessionType, cfg=None
) -> str | None:
    """Pull the authoritative sequence for an accession (§8, sequence-source (a)).

    UniProt → ``.fasta`` (residue string, header stripped); PDB → PDBe molecules
    sequence. Lazy ``requests``; returns ``None`` on any failure (never crashes).
    """
    import requests  # lazy (§8, §14)

    try:
        if type is AccessionType.UNIPROT:
            url = f"https://rest.uniprot.org/uniprotkb/{accession.upper()}.fasta"
            resp = requests.get(
                url, timeout=_timeout(cfg, 30), headers=_headers(cfg)
            )
            if not resp.ok:
                return None
            return _fasta_residues(resp.text)

        if type is AccessionType.PDB:
            # PDBe molecules endpoint returns per-entity sequences (§8).
            pdb_id = accession.lower()
            url = (
                "https://www.ebi.ac.uk/pdbe/api/pdb/entry/molecules/"
                f"{pdb_id}"
            )
            resp = requests.get(
                url, timeout=_timeout(cfg, 30), headers=_headers(cfg)
            )
            if not resp.ok:
                return None
            data = resp.json()
            for molecules in data.values():
                for mol in molecules:
                    seq = mol.get("sequence")
                    if seq:
                        return seq
            return None
    except Exception:
        return None

    return None  # unsupported type → no canonical source here (§8)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _fasta_residues(text: str) -> str | None:
    """Strip FASTA headers/whitespace, returning the residue string."""
    if not text:
        return None
    lines = [ln.strip() for ln in text.splitlines() if not ln.startswith(">")]
    seq = "".join(lines)
    return seq or None


def _timeout(cfg, default: float) -> float:
    """Prefer ``cfg.timeout_s`` when a Config is supplied (§6)."""
    if cfg is not None and getattr(cfg, "timeout_s", None):
        return cfg.timeout_s
    return default


def _headers(cfg) -> dict[str, str]:
    """Polite headers from a Config when available, else a minimal default (§6)."""
    if cfg is not None and getattr(cfg, "http_headers", None):
        return cfg.http_headers
    return {"User-Agent": "litextract/0.1 (structural-biology data extractor)"}
