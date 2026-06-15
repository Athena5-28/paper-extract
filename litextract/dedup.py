"""Deduplication — the "same paper" axis (§10).

Two distinct axes are deliberately separated (§10). This module handles
**duplicate records = the same paper**, at three levels:

  1. **exact DOI** — byte-for-byte identical once normalised;
  2. **version collapse** — a trailing bioRxiv version (``…552285v2``) → its base;
  3. **preprint↔published linkage** — Crossref ``is-preprint-of`` / ``has-preprint``
     (authoritative, :func:`link_via_crossref`), with a ``difflib`` title +
     author-surname-overlap fuzzy match as the offline fallback
     (:func:`link_preprint_published`, ``title_threshold=0.90 author_threshold=0.30``).

The *other* axis — **redundant entries = the same structure across papers** — is
NOT handled here: the depositor-only entity policy (§3) keeps that to one row.

Stdlib only (``difflib``, ``re``); no network, no sibling-module imports at top.
:class:`~litextract.models.ResolvedSource` is imported only for typing.
"""

from __future__ import annotations

import difflib
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid hard runtime coupling; models has no network deps anyway
    from litextract.models import ResolvedSource

# bioRxiv (and most preprint servers) carry a 10.1101/ DOI prefix (§5, §10).
_BIORXIV_PREFIX = "10.1101/"

# A leading DOI-resolver URL or "doi:" scheme to strip when normalising (§10).
_DOI_PREFIX_RE = re.compile(
    r"^\s*(?:https?://(?:dx\.)?doi\.org/|doi:)\s*",
    re.IGNORECASE,
)

# A trailing bioRxiv/medRxiv version suffix: '…552285v2' → drop the 'v2' (§10).
# Anchored to end-of-string so an interior 'v<digits>' inside a real DOI is safe.
_VERSION_SUFFIX_RE = re.compile(r"v\d+$", re.IGNORECASE)

# Tokens that are not author surnames (initials, particles, connectors) — dropped
# before computing surname-overlap Jaccard (§10 fuzzy fallback).
_AUTHOR_STOPWORDS = frozenset(
    {
        "and",
        "et",
        "al",
        "the",
        "de",
        "van",
        "von",
        "der",
        "den",
        "di",
        "da",
        "la",
        "le",
        "del",
        "dos",
        "das",
        "jr",
        "sr",
        "ii",
        "iii",
        "iv",
    }
)


# --------------------------------------------------------------------------- #
# Level 1 + 2 — DOI normalisation and version collapse
# --------------------------------------------------------------------------- #


def normalise_doi(doi: str) -> str:
    """Canonicalise a DOI string (§10).

    Lowercases, strips surrounding whitespace, and removes a leading
    ``https://doi.org/`` / ``http://dx.doi.org/`` / ``doi:`` prefix. DOIs are
    case-insensitive by spec, so lowercasing is the safe canonical form for
    equality comparison. Does NOT collapse versions — see :func:`version_base`.
    """
    if doi is None:  # defensive: callers may hand us a missing field
        return ""
    s = _DOI_PREFIX_RE.sub("", str(doi)).strip()
    return s.lower()


def version_base(doi: str) -> str:
    """Collapse a trailing bioRxiv version suffix to the base DOI (§10).

    ``'10.1101/2024.01.02.552285v2'`` → ``'10.1101/2024.01.02.552285'``. Only
    applies to ``10.1101/`` (bioRxiv/medRxiv) DOIs, whose versions are expressed
    as a ``v<N>`` suffix; every other DOI is normalised but otherwise unchanged.
    """
    base = normalise_doi(doi)
    # Only bioRxiv-style DOIs use the 'v<N>' version convention; leave others be
    # so we never mangle a publisher DOI that happens to end in 'v\d+'.
    if base.startswith(_BIORXIV_PREFIX):
        base = _VERSION_SUFFIX_RE.sub("", base)
    return base


def dedup_exact(dois: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Collapse exact duplicates AND version variants to one canonical (§10, level 1+2).

    Returns ``(kept_canonical_dois, dropped)`` where ``dropped`` is a list of
    ``(duplicate_doi, canonical_doi)`` pairs. The canonical for a group is the
    version-collapsed key; the first input member of each group (in input order)
    that survives keeps its *original* normalised spelling as the kept entry —
    every later member of the same group is reported as dropped against it.

    Order of ``kept`` follows first appearance of each group; duplicates of an
    already-seen group are dropped against the representative chosen first.
    """
    kept: list[str] = []
    dropped: list[tuple[str, str]] = []
    # group key (version-collapsed) -> the representative DOI we kept for it.
    seen: dict[str, str] = {}

    for raw in dois:
        norm = normalise_doi(raw)  # level 1: exact-DOI canonicalisation
        key = version_base(raw)  # level 2: version collapse to a shared key
        if not key:
            # An empty/garbage DOI: treat as its own (empty) group representative
            # so we neither crash nor silently merge unrelated blanks oddly.
            if key in seen:
                dropped.append((norm, seen[key]))
            else:
                seen[key] = norm
                kept.append(norm)
            continue
        if key in seen:
            # Already have a representative for this paper → this is a duplicate.
            dropped.append((norm, seen[key]))
        else:
            seen[key] = norm
            kept.append(norm)

    return kept, dropped


# --------------------------------------------------------------------------- #
# Level 3a — authoritative preprint↔published linkage (Crossref)
# --------------------------------------------------------------------------- #


def link_via_crossref(resolved: list[ResolvedSource]) -> list[tuple[str, str]]:
    """Emit authoritative ``(preprint_doi, published_doi)`` pairs (§10, level 3).

    Reads Crossref relations carried on each :class:`ResolvedSource`:

      - ``.is_preprint_of`` → *this* DOI is the preprint, the value is published;
      - ``.has_preprint``   → *this* DOI is the published one, the value is the
        preprint.

    Pairs are normalised and de-duplicated (a relation often appears on both
    sides). Output order follows first discovery; self-relations are dropped.
    """
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(preprint: str, published: str) -> None:
        p = normalise_doi(preprint)
        q = normalise_doi(published)
        if not p or not q or p == q:
            return
        pair = (p, q)
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)

    for rs in resolved:
        # .is_preprint_of: this DOI is a preprint of the named published work.
        target = getattr(rs, "is_preprint_of", None)
        if target:
            _add(rs.doi, target)
        # .has_preprint: this DOI is the published work; the value is its preprint.
        preprint = getattr(rs, "has_preprint", None)
        if preprint:
            _add(preprint, rs.doi)

    return pairs


# --------------------------------------------------------------------------- #
# Level 3b — offline fuzzy fallback (difflib title + author overlap)
# --------------------------------------------------------------------------- #


def _normalise_title(title: str | None) -> str:
    """Lowercase, collapse non-alphanumerics to single spaces (§10 fuzzy match)."""
    if not title:
        return ""
    s = re.sub(r"[^a-z0-9]+", " ", str(title).lower())
    return s.strip()


def _author_surnames(authors: object) -> set[str]:
    """Extract a set of lowercased surname tokens from an authors field (§10).

    Accepts either a list (of strings or dicts with name-ish keys) or a single
    string (``"Doe, J; Roe, A"`` / ``"Jane Doe and John Roe"`` …). Heuristic:
    split into name chunks on common separators, take the longest alphabetic
    token of each chunk as the surname, drop initials/particles/connectors.
    """
    chunks: list[str] = []

    if authors is None:
        return set()
    if isinstance(authors, (list, tuple, set)):
        for a in authors:
            if isinstance(a, dict):
                # Crossref-ish author records: prefer an explicit family name.
                fam = a.get("family") or a.get("last") or a.get("surname")
                if fam:
                    chunks.append(str(fam))
                    continue
                nm = a.get("name") or a.get("full") or ""
                chunks.append(str(nm))
            else:
                chunks.append(str(a))
    else:
        # A single string: split on ';', '&', ' and ', or newlines into names.
        text = str(authors)
        chunks = re.split(r"\s*(?:;|&|\band\b|\n)\s*", text)

    surnames: set[str] = set()
    for chunk in chunks:
        # "Doe, Jane" → surname before the comma is the most reliable signal.
        if "," in chunk:
            candidate = chunk.split(",", 1)[0]
        else:
            candidate = chunk
        tokens = [t for t in re.findall(r"[a-z]+", candidate.lower())]
        tokens = [t for t in tokens if t not in _AUTHOR_STOPWORDS and len(t) > 1]
        if not tokens:
            continue
        if "," in chunk:
            # Comma form: everything before the comma is the family name; take its
            # longest alphabetic token (handles "Van Der Berg, A").
            surnames.add(max(tokens, key=len))
        else:
            # Free form "Jane Doe": the last token is the surname.
            surnames.add(tokens[-1])
    return surnames


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard overlap of two token sets; 0.0 when either is empty (§10)."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def link_preprint_published(
    papers: list[dict],
    title_threshold: float = 0.90,
    author_threshold: float = 0.30,
) -> list[tuple[str, str]]:
    """Fuzzy offline fallback for preprint↔published linkage (§10, level 3b).

    Each ``paper`` dict has at least ``'doi'``, ``'title'``, ``'authors'`` (a str
    or a list). Two papers are linked when BOTH:

      - ``difflib.SequenceMatcher`` ratio on normalised titles ≥ ``title_threshold``;
      - author surname-token Jaccard overlap ≥ ``author_threshold``.

    Returns a list of ``(preprint_doi, published_doi)`` pairs. When exactly one
    side has a ``10.1101/`` (bioRxiv) DOI it is taken as the preprint; if both or
    neither do, the lexicographically smaller DOI is treated as the preprint so
    the orientation is at least deterministic. Self-pairs and version variants of
    the *same* DOI are skipped (those belong to :func:`dedup_exact`).
    """
    # Pre-compute the comparison features once per paper.
    feats: list[tuple[str, str, set[str]]] = []  # (norm_doi, norm_title, surnames)
    for p in papers:
        doi = normalise_doi(p.get("doi", ""))
        title = _normalise_title(p.get("title"))
        surnames = _author_surnames(p.get("authors"))
        feats.append((doi, title, surnames))

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    n = len(feats)
    for i in range(n):
        doi_i, title_i, auth_i = feats[i]
        if not doi_i or not title_i:
            continue
        for j in range(i + 1, n):
            doi_j, title_j, auth_j = feats[j]
            if not doi_j or not title_j:
                continue
            # Same paper / version variant → not a preprint↔published link (§10).
            if version_base(doi_i) == version_base(doi_j):
                continue

            title_ratio = difflib.SequenceMatcher(None, title_i, title_j).ratio()
            if title_ratio < title_threshold:
                continue
            if _jaccard(auth_i, auth_j) < author_threshold:
                continue

            # Orient the pair: the 10.1101/ side is the preprint when unambiguous.
            i_pre = doi_i.startswith(_BIORXIV_PREFIX)
            j_pre = doi_j.startswith(_BIORXIV_PREFIX)
            if i_pre and not j_pre:
                preprint, published = doi_i, doi_j
            elif j_pre and not i_pre:
                preprint, published = doi_j, doi_i
            else:
                # Ambiguous: deterministic fallback on DOI ordering.
                preprint, published = sorted((doi_i, doi_j))

            pair = (preprint, published)
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)

    return pairs
