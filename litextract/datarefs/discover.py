"""Discover undeposited-data candidates from three handles (§9 discover stage).

Emits :class:`DataReference` **candidates** only — no download happens here
(``file_path`` stays ``None``; :mod:`litextract.datarefs.fetch` resolves them).
The three discovery handles (§9):

1. **Typed external accessions** among the §8 ``hits`` — EMDB / AlphaFold DB /
   GenBank / ENA map onto their :class:`RefType`. PDB / UniProt are *deposited*
   data (§8) so they are skipped here *unless* they surface as explicit data
   pointers — but per scope (§9) we treat them as §8's job and skip them.
2. **Supplementary links** carried on ``doc.supplementary`` (JATS
   ``<supplementary-material>``/``<media>`` ``xlink:href`` — zero scraping, §7).
3. **Repository DOIs** (Zenodo / Figshare / Dryad / OSF) and **GitHub URLs**
   parsed by regex from the ``data_availability`` section text.

Every candidate is stamped with ``paper_doi`` + ``paper_title`` (§3, §9), the
universal tracking handles. This module is offline-core: it imports no network
library and only touches :mod:`litextract.models` at module top.
"""

from __future__ import annotations

import re

from litextract.models import (
    AccessionHit,
    AccessionType,
    DataClass,
    DataReference,
    RefType,
    SectionedDoc,
)

# --------------------------------------------------------------------------- #
# Repository-DOI / GitHub regexes (§9 handle 3)
# --------------------------------------------------------------------------- #
#
# Repository DOIs we resolve through DataCite (so no per-repo code, §9): the
# registrant prefix or the host name pins the repository. We capture the bare
# ``10.xxxx/...`` DOI; DataCite keys on the DOI itself, not the host.
#
# Known DataCite-registered dataset-repository DOI prefixes / hosts:
#   Zenodo   10.5281/zenodo.<id>
#   Figshare 10.6084/m9.figshare.<id>   (also figshare.com/articles links)
#   Dryad    10.5061/dryad.<id>          (also datadryad.org)
#   OSF      10.17605/osf.io/<id>        (also osf.io/<id>)
_REPO_DOI_RE = re.compile(
    r"""
    \b
    10\.                                  # DOI registrant root
    (?:
        5281/zenodo\.\d+                  # Zenodo
      | 6084/m9\.figshare\.\d+(?:\.v\d+)? # Figshare (numeric id + optional .vN)
      | 5061/dryad\.[\w.]+                # Dryad
      | 17605/osf\.io/\w+                 # OSF (DOI form)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Bare repository landing URLs that carry no DOI in the prose but still name a
# DataCite-resolvable deposit (we keep the URL; fetch tries to recover a DOI).
_REPO_URL_RE = re.compile(
    r"""
    \bhttps?://
    (?:www\.)?
    (?:
        zenodo\.org/record/\d+
      | figshare\.com/(?:articles|s)/[\w./-]+
      | (?:data)?dryad\.org/[\w./-]+
      | osf\.io/\w+
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# GitHub repository URL → github.com/owner/repo (stop at the repo segment; drop
# trailing /tree/... or .git). Owner/repo allow the GitHub character set.
_GITHUB_RE = re.compile(
    r"""
    \bhttps?://
    (?:www\.)?
    github\.com/
    (?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})?)   # owner
    /
    (?P<repo>[A-Za-z0-9_.-]+?)                       # repo (non-greedy)
    (?=$|[\s/)\].,;>"']|\.git\b)                     # boundary
    """,
    re.IGNORECASE | re.VERBOSE,
)

# §9: which §8 accession types are *external/undeposited* data pointers. PDB and
# UniProt are deposited (§8) → not emitted here.
_EXTERNAL_ACCESSION_TYPES: dict[AccessionType, RefType] = {
    AccessionType.EMDB: RefType.EMDB,
    AccessionType.ALPHAFOLD: RefType.ALPHAFOLD,
    AccessionType.GENBANK: RefType.GENBANK,
    AccessionType.ENA: RefType.ENA,
}

# Public landing URL templates per accession ref-type (source_url for provenance;
# fetch.py re-derives the actual download endpoint).
_ACCESSION_LANDING: dict[RefType, str] = {
    RefType.EMDB: "https://www.ebi.ac.uk/emdb/{id}",  # id already carries 'EMD-' (§8 _EMDB_RE)
    RefType.ALPHAFOLD: "https://alphafold.ebi.ac.uk/entry/{id}",
    RefType.GENBANK: "https://www.ncbi.nlm.nih.gov/nuccore/{id}",
    RefType.ENA: "https://www.ebi.ac.uk/ena/browser/view/{id}",
}


def discover(
    doc: SectionedDoc,
    hits: list[AccessionHit],
    cfg: object,  # litextract.config.Config — kept loose to avoid a hard import cycle
) -> list[DataReference]:
    """Emit undeposited-data :class:`DataReference` candidates for one paper (§9).

    No download occurs; every returned candidate has ``file_path=None`` and an
    empty ``parsed_payload``. ``classify`` later confirms ``data_class``/``ref_type``
    and re-stamps provenance. Candidates are de-duplicated on
    ``(ref_type, accession_or_doi, source_url)`` so the same supplement or DOI
    appearing twice yields one row.
    """
    paper_doi = doc.doi
    paper_title = doc.title

    out: list[DataReference] = []
    seen: set[tuple[str, str | None, str]] = set()

    def _add(ref: DataReference) -> None:
        key = (ref.ref_type.value, ref.accession_or_doi, ref.source_url)
        if key in seen:
            return
        seen.add(key)
        out.append(ref)

    # -- handle 1: typed external accessions from §8 ------------------------- #
    for hit in hits or []:
        ref_type = _EXTERNAL_ACCESSION_TYPES.get(hit.type)
        if ref_type is None:
            continue  # PDB / UniProt are deposited (§8) — skip here
        landing = _ACCESSION_LANDING[ref_type].format(id=hit.accession)
        _add(
            DataReference(
                paper_doi=paper_doi,
                paper_title=paper_title,
                ref_type=ref_type,
                data_class=DataClass.OTHER,  # refined in classify after fetch/parse
                accession_or_doi=hit.accession,
                source_url=landing,
                origin_section=hit.section or "other",
                retrieval="accession lookup",
            )
        )

    # -- handle 2: JATS supplementary links (no scraping, §7/§9) ------------- #
    for supp in doc.supplementary or []:
        href = supp.href
        if not href:
            continue
        _add(
            DataReference(
                paper_doi=paper_doi,
                paper_title=paper_title,
                ref_type=RefType.REPO_DOI,  # provisional; classify refines by file type
                data_class=DataClass.OTHER,
                accession_or_doi=None,
                source_url=href,
                origin_section="supplementary",
                retrieval="supplement link",
            )
        )

    # -- handle 3: repository DOIs + GitHub from the DAS text ----------------- #
    das_text = doc.section_text("data_availability") if doc.has_section(
        "data_availability"
    ) else ""

    if das_text:
        for m in _REPO_DOI_RE.finditer(das_text):
            doi_str = m.group(0)
            _add(
                DataReference(
                    paper_doi=paper_doi,
                    paper_title=paper_title,
                    ref_type=RefType.REPO_DOI,
                    data_class=DataClass.OTHER,
                    accession_or_doi=doi_str,
                    source_url=f"https://doi.org/{doi_str}",
                    origin_section="data_availability",
                    retrieval="DataCite manifest",
                )
            )

        for m in _REPO_URL_RE.finditer(das_text):
            url = m.group(0)
            _add(
                DataReference(
                    paper_doi=paper_doi,
                    paper_title=paper_title,
                    ref_type=RefType.REPO_DOI,
                    data_class=DataClass.OTHER,
                    accession_or_doi=None,  # fetch.py recovers a DOI via DataCite
                    source_url=url,
                    origin_section="data_availability",
                    retrieval="DataCite manifest",
                )
            )

        for m in _GITHUB_RE.finditer(das_text):
            owner = m.group("owner")
            repo = m.group("repo").rstrip(".")  # tolerate a trailing dot from prose
            slug = f"{owner}/{repo}"
            _add(
                DataReference(
                    paper_doi=paper_doi,
                    paper_title=paper_title,
                    ref_type=RefType.GITHUB,
                    data_class=DataClass.OTHER,
                    accession_or_doi=slug,
                    source_url=f"https://github.com/{slug}",
                    origin_section="data_availability",
                    retrieval="GitHub path",
                )
            )

    return out
