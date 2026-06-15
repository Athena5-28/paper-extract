"""Resolve + download an undeposited-data candidate (§9 fetch stage).

Mirrors §6 fetch: cache-first, polite, route-by-type. One DataReference in →
the same reference out with ``file_path`` set on success (or left ``None`` with a
note appended to ``parsed_payload`` on failure — this stage **never raises**, so
the run survives an offline environment or a dead link, §9).

Routing by ``ref_type`` (§9 taxonomy table):

* ``REPO_DOI`` → **one** DataCite call (``api.datacite.org/dois/{doi}``) → pick a
  downloadable file from the manifest → download. No per-repository code for
  Zenodo / Figshare / Dryad / OSF — DataCite is the universal resolver (§9).
* ``GITHUB`` → GitHub contents API repo file listing → download the first
  recognised data file (``.fasta``/``.fa``/``.cif``/``.pdb``/``.xlsx``).
* ``EMDB`` / ``ALPHAFOLD`` / ``GENBANK`` / ``ENA`` → the relevant DB fetch.
* supplement ``href`` → direct download; a *relative* href that cannot be made
  absolute is left unresolved (``file_path=None`` + note), since this stage has
  no publisher base URL (that lived in §5/§6).

Caching reuses §6's on-disk store via lazy ``from litextract.fetch import …``.
Network code is requests-based (this is a network stage, §2) but every call is
wrapped so an offline run degrades to ``file_path=None``.
"""

from __future__ import annotations

import hashlib
import os
import urllib.parse
from pathlib import Path

import requests  # network stage (§2) — top-level import is allowed here

from litextract.models import DataReference, RefType

# Data-file extensions we know how to parse downstream (§9 parse stage). Used to
# choose *which* file to pull from a multi-file DataCite/GitHub manifest.
_PARSEABLE_EXTS: tuple[str, ...] = (
    ".fasta",
    ".fa",
    ".faa",
    ".fna",
    ".fastq",  # listed for completeness; parse handles FASTA-family
    ".cif",
    ".mmcif",
    ".pdb",
    ".ent",
    ".xlsx",
    ".csv",
    ".tsv",
)


# --------------------------------------------------------------------------- #
# §6 cache integration (lazy) — degrade to a local fallback if the sibling
# fetch module is unavailable / has a different surface during the parallel build.
# --------------------------------------------------------------------------- #


def _cfg_cache_dir(cfg: object) -> Path:
    """Best-effort cache directory from a Config-like object (§6)."""
    for attr in ("cache_dir", "corpus_dir"):
        val = getattr(cfg, attr, None)
        if val is not None:
            return Path(val)
    return Path("corpus")


def _fallback_cache_paths(cfg: object, key: str) -> tuple[Path, Path]:
    """Local mirror of §6's ``corpus/<sha1[:16]>.bin`` + ``.meta`` layout."""
    base = _cfg_cache_dir(cfg)
    return base / f"{key}.bin", base / f"{key}.meta"


def _cache_lookup(cfg: object, key: str) -> bytes | None:
    """Return cached bytes for ``key`` if present (§6 cache-first), else None.

    Uses the sibling §6 helper ``read_cache(corpus_dir, key) -> (bytes, dict)|None``;
    falls back to the local ``<key>.bin`` mirror if that import is unavailable.
    """
    corpus_dir = _cfg_cache_dir(cfg)
    try:
        from litextract.fetch import read_cache  # lazy, parallel-build safe (§6)

        result = read_cache(corpus_dir, key)
        if result:
            content = result[0] if isinstance(result, tuple) else result
            if content:
                return bytes(content)
    except Exception:
        pass
    # Local fallback (mirrors §6 layout exactly).
    bin_path, _ = _fallback_cache_paths(cfg, key)
    try:
        if bin_path.exists():
            return bin_path.read_bytes()
    except OSError:
        pass
    return None


def _cache_store(cfg: object, key: str, content: bytes, meta: dict) -> Path | None:
    """Persist ``content`` under ``key`` and return its on-disk path (§6).

    Uses the sibling §6 helper ``write_cache(corpus_dir, key, content, meta)``;
    falls back to writing the local ``<key>.bin`` mirror directly.
    """
    corpus_dir = _cfg_cache_dir(cfg)
    try:
        from litextract.fetch import write_cache  # lazy (§6)

        write_cache(corpus_dir, key, content, meta)
    except Exception:
        pass
    bin_path = _resolve_cache_bin_path(cfg, key)
    try:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
        if not bin_path.exists():
            bin_path.write_bytes(content)
        return bin_path
    except OSError:
        return None


def _resolve_cache_bin_path(cfg: object, key: str) -> Path:
    """The .bin path for ``key`` (sibling ``cache_paths(corpus_dir, key)``, §6)."""
    corpus_dir = _cfg_cache_dir(cfg)
    try:
        from litextract.fetch import cache_paths  # lazy (§6)

        paths = cache_paths(corpus_dir, key)
        if isinstance(paths, (tuple, list)) and paths:
            return Path(paths[0])
        if isinstance(paths, (str, os.PathLike)):
            return Path(paths)
    except Exception:
        pass
    bin_path, _ = _fallback_cache_paths(cfg, key)
    return bin_path


def _make_key(cfg: object, seed: str) -> str:
    """Cache key for an arbitrary URL/DOI seed (§6 keys on sha1, DOIs hold ``/``)."""
    try:
        from litextract.fetch import cache_key  # lazy (§6)

        return str(cache_key(seed))
    except Exception:
        return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# HTTP helpers (every call degrades gracefully — never raises out of fetch_dataref)
# --------------------------------------------------------------------------- #


def _headers(cfg: object) -> dict[str, str]:
    hdrs = getattr(cfg, "http_headers", None)
    if isinstance(hdrs, dict):
        return dict(hdrs)
    return {"User-Agent": "litextract/0.1 (structural-biology data extractor)"}


def _timeout(cfg: object) -> float:
    return float(getattr(cfg, "timeout_s", 30.0) or 30.0)


def _http_get(
    cfg: object, url: str, *, accept: str | None = None, extra_headers: dict | None = None
) -> requests.Response | None:
    """GET with config timeout/headers; return None on any failure (offline-safe)."""
    headers = _headers(cfg)
    if accept:
        headers = {**headers, "Accept": accept}
    if extra_headers:
        headers = {**headers, **extra_headers}
    try:
        resp = requests.get(url, headers=headers, timeout=_timeout(cfg))
    except Exception:
        return None
    if resp.status_code != 200:
        return None
    return resp


def _note(ref: DataReference, text: str) -> None:
    """Append a human-readable note to ``parsed_payload`` without losing prior notes."""
    if ref.parsed_payload:
        ref.parsed_payload = f"{ref.parsed_payload}\n[fetch] {text}"
    else:
        ref.parsed_payload = f"[fetch] {text}"


def _download_to_cache(
    cfg: object, ref: DataReference, url: str, *, filename_hint: str | None = None
) -> bool:
    """Download ``url`` into the §6 cache and set ``ref.file_path``; True on success.

    Cache-first (§6): if this URL's blob is already on disk, reuse it without
    touching the network. The cache key carries the file extension so a warm
    lookup still routes ``parse_dataref`` by file type.
    """
    # We can't know the extension before the first download (it can come from the
    # Content-Type), so derive it from the URL/hint for the cache-first probe and
    # accept either that or the eventual download-time extension.
    pre_ext = _ext_from(url, filename_hint, None)
    pre_key = _make_key(cfg, url) + pre_ext
    cached_path = _resolve_cache_bin_path(cfg, pre_key)
    if _cache_lookup(cfg, pre_key) is not None and cached_path.exists():
        ref.file_path = str(cached_path)
        return True

    resp = _http_get(cfg, url)
    if resp is None:
        _note(ref, f"download failed or offline: {url}")
        return False
    content = resp.content
    if not content:
        _note(ref, f"empty response: {url}")
        return False
    # Preserve an extension so parse.py can dispatch by file type (§9 parse).
    ext = _ext_from(url, filename_hint, resp.headers.get("Content-Type"))
    key = _make_key(cfg, url) + ext
    meta = {
        "source_url": url,
        "ref_type": ref.ref_type.value,
        "paper_doi": ref.paper_doi,
        "content_type": resp.headers.get("Content-Type", ""),
    }
    path = _cache_store(cfg, key, content, meta)
    if path is None:
        _note(ref, f"could not write cache for: {url}")
        return False
    ref.file_path = str(path)
    return True


def _ext_from(url: str, filename_hint: str | None, content_type: str | None) -> str:
    """Best-effort file extension for cache naming (drives parse dispatch, §9)."""
    for cand in (filename_hint, urllib.parse.urlparse(url).path):
        if not cand:
            continue
        suffix = Path(cand).suffix.lower()
        if suffix and len(suffix) <= 7:
            return suffix
    ct = (content_type or "").lower()
    if "fasta" in ct:
        return ".fasta"
    if "cif" in ct:
        return ".cif"
    if "spreadsheet" in ct or "openxmlformats-officedocument.spreadsheetml" in ct:
        return ".xlsx"
    return ".bin"


def _pick_parseable(names: list[str]) -> str | None:
    """From candidate filenames/urls pick the first parseable one (§9 parse fmts)."""
    for name in names:
        low = name.lower()
        for ext in _PARSEABLE_EXTS:
            if low.endswith(ext):
                return name
    return names[0] if names else None


# --------------------------------------------------------------------------- #
# Per-ref-type resolvers
# --------------------------------------------------------------------------- #


def _normalise_doi(value: str) -> str:
    """Strip a ``https://doi.org/`` / ``doi:`` prefix down to the bare DOI (§9)."""
    v = value.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if v.lower().startswith(prefix):
            v = v[len(prefix):]
            break
    return v.strip()


def _fetch_repo_doi(cfg: object, ref: DataReference) -> None:
    """REPO_DOI → one DataCite call → manifest → download (§9, no per-repo code)."""
    doi = ref.accession_or_doi
    if not doi:
        # A bare repository URL with no DOI in prose: we cannot resolve a manifest
        # without a DOI, so record the limitation and stop (rung-2 boundary, §9).
        _note(ref, "repository URL without a DataCite DOI; manifest unresolved")
        return
    doi = _normalise_doi(doi)
    api = f"https://api.datacite.org/dois/{urllib.parse.quote(doi, safe='')}"
    resp = _http_get(cfg, api, accept="application/vnd.api+json")
    if resp is None:
        _note(ref, f"DataCite lookup failed or offline: {doi}")
        return
    try:
        payload = resp.json()
    except ValueError:
        _note(ref, "DataCite returned non-JSON")
        return

    # DataCite media/files live under attributes; harvest any direct file URLs.
    file_urls = _datacite_file_urls(payload)
    if not file_urls:
        _note(ref, "DataCite manifest had no downloadable file URLs")
        return
    chosen = _pick_parseable(file_urls)
    if chosen is None:
        _note(ref, "no parseable file in DataCite manifest")
        return
    _download_to_cache(cfg, ref, chosen)


def _datacite_file_urls(payload: dict) -> list[str]:
    """Extract candidate file URLs from a DataCite ``/dois/{doi}`` response (§9)."""
    urls: list[str] = []
    data = payload.get("data") if isinstance(payload, dict) else None
    attrs = data.get("attributes", {}) if isinstance(data, dict) else {}

    # 1) media records (preferred — direct content links).
    for media in attrs.get("media", []) or []:
        if isinstance(media, dict):
            url = media.get("url")
            if url:
                urls.append(url)

    # 2) contentUrl (DataCite sometimes carries direct file URLs here).
    content_url = attrs.get("contentUrl")
    if isinstance(content_url, str):
        urls.append(content_url)
    elif isinstance(content_url, list):
        urls.extend(u for u in content_url if isinstance(u, str))

    # 3) Zenodo-style "files" relations occasionally surface in relatedIdentifiers
    #    as IsSupplementedBy / HasPart URLs.
    for rel in attrs.get("relatedIdentifiers", []) or []:
        if not isinstance(rel, dict):
            continue
        rid = rel.get("relatedIdentifier")
        rtype = (rel.get("relatedIdentifierType") or "").upper()
        if rid and rtype == "URL" and any(
            rid.lower().endswith(ext) for ext in _PARSEABLE_EXTS
        ):
            urls.append(rid)

    # De-dup, preserve order.
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _fetch_github(cfg: object, ref: DataReference) -> None:
    """GITHUB → contents API listing → download first parseable data file (§9)."""
    slug = ref.accession_or_doi
    if not slug or "/" not in slug:
        _note(ref, "GitHub ref without owner/repo slug")
        return
    owner, _, repo = slug.partition("/")
    api = f"https://api.github.com/repos/{owner}/{repo}/contents"
    # Authenticate when a token is available: lifts GitHub's 60 req/hr
    # unauthenticated limit to 5000/hr — essential for a batch with many repos (§9).
    token = getattr(cfg, "github_token", None) or os.environ.get("GITHUB_TOKEN")
    auth = {"Authorization": f"Bearer {token}"} if token else None
    resp = _http_get(cfg, api, accept="application/vnd.github+json", extra_headers=auth)
    if resp is None:
        _note(ref, f"GitHub contents listing failed, rate-limited, or offline: {slug}")
        return
    try:
        entries = resp.json()
    except ValueError:
        _note(ref, "GitHub returned non-JSON")
        return
    if not isinstance(entries, list):
        _note(ref, "GitHub contents response was not a listing")
        return

    files = [
        e for e in entries
        if isinstance(e, dict) and e.get("type") == "file" and e.get("download_url")
    ]
    if not files:
        _note(ref, "GitHub repo root had no downloadable files")
        return
    names = [e.get("name", "") for e in files]
    chosen_name = _pick_parseable(names)
    chosen = next(
        (e for e in files if e.get("name") == chosen_name), files[0]
    )
    download_url = chosen.get("download_url")
    if not download_url:
        _note(ref, "GitHub file had no download_url")
        return
    _download_to_cache(cfg, ref, download_url, filename_hint=chosen.get("name"))


# DB fetch endpoints for typed accessions (§9 taxonomy table). Direct file URLs
# chosen so parse.py can dispatch on extension.
def _fetch_emdb(cfg: object, ref: DataReference) -> None:
    acc = (ref.accession_or_doi or "").upper()
    num = acc.replace("EMD-", "").replace("EMD_", "").lstrip("0") or "0"
    # EMDB header XML carries the cryo-EM map metadata (paired with PDB, §9).
    url = f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{num}/header/emd-{num}.xml"
    if not _download_to_cache(cfg, ref, url, filename_hint=f"emd-{num}.xml"):
        # Fallback to the EMDB REST entry JSON.
        alt = f"https://www.ebi.ac.uk/emdb/api/entry/EMD-{num}"
        _download_to_cache(cfg, ref, alt, filename_hint=f"EMD-{num}.json")


def _fetch_alphafold(cfg: object, ref: DataReference) -> None:
    acc = (ref.accession_or_doi or "").strip()
    # AlphaFold DB predicted-model .cif (§9). Accession form AF-<UniProt>-F1.
    uniprot = acc
    if acc.upper().startswith("AF-"):
        parts = acc.split("-")
        if len(parts) >= 2:
            uniprot = parts[1]
    url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_v4.cif"
    _download_to_cache(cfg, ref, url, filename_hint=f"AF-{uniprot}-F1.cif")


def _fetch_genbank(cfg: object, ref: DataReference) -> None:
    acc = (ref.accession_or_doi or "").strip()
    if not acc:
        _note(ref, "GenBank/ENA ref without accession")
        return
    # NCBI E-utilities efetch → nucleotide FASTA (§9 GenBank/ENA payload).
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={urllib.parse.quote(acc)}&rettype=fasta&retmode=text"
    )
    _download_to_cache(cfg, ref, url, filename_hint=f"{acc}.fasta")


def _fetch_ena(cfg: object, ref: DataReference) -> None:
    acc = (ref.accession_or_doi or "").strip()
    if not acc:
        _note(ref, "ENA ref without accession")
        return
    # ENA browser FASTA endpoint (§9).
    url = f"https://www.ebi.ac.uk/ena/browser/api/fasta/{urllib.parse.quote(acc)}"
    if not _download_to_cache(cfg, ref, url, filename_hint=f"{acc}.fasta"):
        _fetch_genbank(cfg, ref)  # NCBI can mirror ENA accessions


def _fetch_supplement(cfg: object, ref: DataReference) -> None:
    """Supplement href → direct download; relative/unresolvable → file_path=None (§9)."""
    href = ref.source_url
    if not href:
        _note(ref, "supplement reference had no href")
        return
    parsed = urllib.parse.urlparse(href)
    if not parsed.scheme or not parsed.netloc:
        # Relative href and we have no publisher base here (§5/§6 owned that),
        # so the supplement cannot be resolved — leave file_path=None (§9).
        _note(ref, f"relative/unresolvable supplement href: {href}")
        return
    _download_to_cache(cfg, ref, href)


# Dispatch table by ref_type. Supplement links arrive as REPO_DOI with
# retrieval == "supplement link", so we branch on retrieval there.
_DB_DISPATCH = {
    RefType.EMDB: _fetch_emdb,
    RefType.ALPHAFOLD: _fetch_alphafold,
    RefType.GENBANK: _fetch_genbank,
    RefType.ENA: _fetch_ena,
}


def fetch_dataref(ref: DataReference, cfg: object) -> DataReference:
    """Resolve + download one candidate, caching like §6; never raises (§9).

    On success ``ref.file_path`` points at the cached blob (extension preserved so
    :func:`parse_dataref` can dispatch by file type). On any failure — offline,
    HTTP error, unresolvable relative href — ``file_path`` stays ``None`` and a
    diagnostic note is appended to ``parsed_payload``.
    """
    # Cache-first (§6): if we already have this URL's blob, reuse it.
    try:
        # Supplement links and DB/repo refs all key on the eventual download URL,
        # which we don't know until resolution for DataCite/GitHub. For direct-URL
        # refs (supplement, accession landing) a cheap pre-check still helps.
        if ref.file_path and Path(ref.file_path).exists():
            return ref

        retrieval = (ref.retrieval or "").lower()
        if ref.ref_type in _DB_DISPATCH:
            _DB_DISPATCH[ref.ref_type](cfg, ref)
        elif ref.ref_type is RefType.GITHUB:
            _fetch_github(cfg, ref)
        elif ref.ref_type is RefType.REPO_DOI:
            if "supplement" in retrieval:
                _fetch_supplement(cfg, ref)
            else:
                _fetch_repo_doi(cfg, ref)
        else:
            # PDB / UNIPROT shouldn't reach here (deposited, §8); be defensive.
            _note(ref, f"unhandled ref_type for B/C fetch: {ref.ref_type.value}")
    except Exception as exc:  # last-resort guard — fetch must never crash the run (§9)
        _note(ref, f"unexpected fetch error: {exc!r}")
    return ref
