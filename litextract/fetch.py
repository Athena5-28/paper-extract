"""Fetch stage — pluggable fetchers + fallback chain + DOI-keyed cache (§6).

NETWORK STAGE: ``import requests`` at module top is allowed here (unlike the
offline core). One interface (:class:`BaseFetcher`), several impls — one per
:class:`~litextract.models.RouteKind` — walked as a *fallback chain* in
route-priority order by :class:`FetchOrchestrator`. Every success is cached on
disk keyed by DOI, so a previously fetched DOI never touches the network; the
cache is also the test-fixture store (a fetched blob is a deterministic,
offline, replayable input).

Cache convention is **reused by §9** (``datarefs/fetch.py``):
``corpus/<sha1(doi)[:16]>.bin`` + ``.meta`` (sha1 because DOIs contain ``/``).

Sibling litextract modules are imported lazily (none are needed here); only the
network-free contract (``models``/``config``) is imported at module top.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests  # §6: network stage — top-level requests import is permitted here.

from .config import Config
from .models import (
    DocFormat,
    RawDocument,
    ResolvedSource,
    Route,
    RouteKind,
)

# --------------------------------------------------------------------------- #
# Cloudflare-capable transport (§6)
# --------------------------------------------------------------------------- #
# bioRxiv full text sits behind a Cloudflare *managed JS challenge*: a plain
# requests client gets HTTP 403 + a "Just a moment" page regardless of headers,
# because the challenge keys off the TLS/JA3 + HTTP/2 fingerprint, not the UA.
# curl_cffi can impersonate a real Chrome's fingerprint, which passes the
# challenge and returns the actual PDF. We prefer it when installed and fall back
# to plain requests otherwise (so the library still imports + works without it,
# just with the old Cloudflare ceiling). Override the profile / disable via
# $LITEXTRACT_IMPERSONATE ("" disables impersonation and forces requests).
try:  # optional dependency — degrade gracefully if absent
    from curl_cffi import requests as _curl_requests  # type: ignore
except Exception:  # pragma: no cover - exercised only where curl_cffi is missing
    _curl_requests = None

_IMPERSONATE = os.environ.get("LITEXTRACT_IMPERSONATE", "chrome").strip()


def _impersonation_active() -> bool:
    """True when the curl_cffi browser-impersonation transport should be used."""
    return _curl_requests is not None and bool(_IMPERSONATE)

# --------------------------------------------------------------------------- #
# Cache convention (§6; REUSED by §9 datarefs/fetch)
# --------------------------------------------------------------------------- #


def cache_key(s: str) -> str:
    """Deterministic 16-hex cache key for any string (DOI, URL, …).

    sha1 (not md5/blake) per §6 because DOIs contain ``/`` and we want a flat,
    filesystem-safe key. Truncated to 16 hex chars (64 bits) — collision-free at
    corpus scale, short on disk.
    """
    import hashlib  # local import keeps the top clean; hashlib is stdlib anyway.

    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def cache_paths(corpus_dir: Path | str, key: str) -> tuple[Path, Path]:
    """Return ``(<key>.bin, <key>.meta)`` paths inside ``corpus_dir`` (§6)."""
    base = Path(corpus_dir)
    return base / f"{key}.bin", base / f"{key}.meta"


def write_cache(
    corpus_dir: Path | str, key: str, content: bytes, meta: dict
) -> None:
    """Persist a fetched blob: ``<key>.bin`` (raw bytes) + ``<key>.meta`` (json).

    Creates ``corpus_dir`` if needed so callers need not pre-create it (§6).
    """
    base = Path(corpus_dir)
    base.mkdir(parents=True, exist_ok=True)
    bin_path, meta_path = cache_paths(base, key)
    bin_path.write_bytes(content)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def read_cache(corpus_dir: Path | str, key: str) -> tuple[bytes, dict] | None:
    """Read back a cached blob + meta, or ``None`` if either file is absent (§6)."""
    bin_path, meta_path = cache_paths(corpus_dir, key)
    if not (bin_path.exists() and meta_path.exists()):
        return None
    content = bin_path.read_bytes()
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        # Corrupt/partial meta → treat as a cache miss rather than crash (§6).
        return None
    if not isinstance(meta, dict):
        return None
    return content, meta


# --------------------------------------------------------------------------- #
# Fetchers — one interface, one impl per RouteKind (§6)
# --------------------------------------------------------------------------- #


class BaseFetcher:
    """Fetcher interface (§6). Each concrete fetcher maps exactly one RouteKind.

    ``fetch`` returns a :class:`RawDocument` on success or ``None`` if this route
    yielded nothing (so the orchestrator can continue the fallback chain). It
    must never raise on a network failure — a failed live request is a ``None``.
    """

    #: The route kind this fetcher handles; the orchestrator dispatches on it.
    route_kind: RouteKind | None = None

    def __init__(self) -> None:
        #: Why the most recent fetch yielded nothing — surfaced in orchestrator
        #: notes so "no document" becomes e.g. "403 cloudflare-challenge" / "404".
        self.last_note: str | None = None

    def fetch(self, doi: str, route: Route, cfg: Config) -> RawDocument | None:
        raise NotImplementedError

    # -- shared HTTP helper ------------------------------------------------- #

    def _transport_get(self, url, headers, params, cfg):
        """One GET via the Cloudflare-capable transport, else plain requests (§6).

        When curl_cffi is available we impersonate a real Chrome (TLS/JA3 + HTTP/2
        fingerprint), which is what passes Cloudflare's managed challenge — and we
        deliberately do NOT inject litextract's polite UA there, because a
        non-browser UA can re-trigger the challenge. The requests fallback keeps
        the polite ``mailto`` UA for the (non-Cloudflare) API hosts.
        """
        if _impersonation_active():
            return _curl_requests.get(
                url,
                headers=headers or None,
                params=params,
                timeout=cfg.timeout_s,
                impersonate=_IMPERSONATE,
                allow_redirects=True,
            )
        merged = dict(cfg.http_headers)
        merged.update(headers or {})
        return requests.get(
            url, headers=merged, params=params, timeout=cfg.timeout_s,
            allow_redirects=True,
        )

    def _get(
        self,
        url: str,
        cfg: Config,
        *,
        accept: str | None = None,
        params: dict | None = None,
        extra_headers: dict | None = None,
    ):
        """GET with cfg retries/timeout; ``None`` on persistent failure (§6).

        Retries on connection errors, timeouts, and 5xx; gives up on 4xx
        (a 403/404 will not improve on retry). Never raises. On a ``None`` result
        records a human-readable reason in :attr:`last_note` (status / Cloudflare
        challenge / connection error) for the orchestrator to surface.
        """
        self.last_note = None
        headers: dict[str, str] = {}
        if accept:
            headers["Accept"] = accept
        if extra_headers:
            headers.update(extra_headers)
        attempts = max(1, int(cfg.max_retries))
        for attempt in range(attempts):
            try:
                resp = self._transport_get(url, headers, params, cfg)
            except Exception as exc:  # network-layer failure (requests OR curl_cffi).
                self.last_note = f"connection error: {type(exc).__name__}"
                self._backoff(attempt, cfg)
                continue
            status = getattr(resp, "status_code", 0)
            if status >= 500:  # transient server error → retry.
                self.last_note = f"HTTP {status} (server error)"
                self._backoff(attempt, cfg)
                continue
            if status >= 400:  # client error → no point retrying.
                self.last_note = self._classify_4xx(status, resp)
                return None
            return resp
        return None

    @staticmethod
    def _classify_4xx(status: int, resp) -> str:
        """Human-readable reason for a 4xx — distinguishes Cloudflare 403 vs 404."""
        if status == 404:
            return "HTTP 404 (not found)"
        if status == 403:
            server = ""
            try:
                server = (resp.headers.get("server") or "").lower()
                cf_flag = resp.headers.get("cf-mitigated")
            except Exception:
                cf_flag = None
            body = b""
            try:
                body = (resp.content or b"")[:2000].lower()
            except Exception:
                pass
            if (
                cf_flag
                or "cloudflare" in server
                or b"just a moment" in body
                or b"challenge-platform" in body
                or b"cf-chl" in body
            ):
                return "HTTP 403 (cloudflare challenge)"
            return "HTTP 403 (forbidden)"
        return f"HTTP {status} (client error)"

    @staticmethod
    def _backoff(attempt: int, cfg: Config) -> None:
        """Linear backoff between retries, bounded by the politeness floor."""
        if attempt + 1 < max(1, int(cfg.max_retries)):
            time.sleep(min(cfg.min_interval_s * (attempt + 1), cfg.timeout_s))


class EuropePMCFetcher(BaseFetcher):
    """Europe PMC full-text JATS (§6). Cleanest route — no PDF parsing."""

    route_kind = RouteKind.EUROPEPMC_JATS

    def fetch(self, doi: str, route: Route, cfg: Config) -> RawDocument | None:
        resp = self._get(route.url, cfg, accept="application/xml")
        if resp is None:
            return None
        if not resp.content:
            self.last_note = "empty body"
            return None
        # Europe PMC returns an empty/sentinel body when it lacks the full text.
        if b"<" not in resp.content[:512]:
            self.last_note = "no full text (empty/sentinel body)"
            return None
        return RawDocument(
            doi=doi,
            content=resp.content,
            doc_format=route.doc_format or DocFormat.JATS_XML,
            source_url=route.url,
            route_kind=self.route_kind,
            mimetype=route.mimetype or resp.headers.get("Content-Type"),
        )


class UnpaywallOAFetcher(BaseFetcher):
    """Unpaywall best-OA-location PDF or landing HTML (§6).

    Handles both ``UNPAYWALL_PDF`` and ``UNPAYWALL_HTML`` route kinds; the route
    itself carries the resolved OA URL and the expected ``doc_format``.
    """

    route_kind = RouteKind.UNPAYWALL_PDF  # also serves UNPAYWALL_HTML.

    def fetch(self, doi: str, route: Route, cfg: Config) -> RawDocument | None:
        accept = (
            "application/pdf"
            if route.doc_format == DocFormat.PDF
            else "text/html,application/xhtml+xml"
        )
        resp = self._get(route.url, cfg, accept=accept)
        if resp is None:
            return None
        if not resp.content:
            self.last_note = "empty body"
            return None
        return RawDocument(
            doi=doi,
            content=resp.content,
            doc_format=route.doc_format or DocFormat.PDF,
            source_url=route.url,
            route_kind=route.kind,  # preserve PDF-vs-HTML distinction.
            mimetype=route.mimetype or resp.headers.get("Content-Type"),
        )


class CrossrefTDMFetcher(BaseFetcher):
    """Crossref text-and-data-mining full-text link (§6)."""

    route_kind = RouteKind.CROSSREF_TDM

    def fetch(self, doi: str, route: Route, cfg: Config) -> RawDocument | None:
        accept = (
            "application/pdf"
            if route.doc_format == DocFormat.PDF
            else (route.mimetype or "application/xml")
        )
        resp = self._get(route.url, cfg, accept=accept)
        if resp is None:
            return None
        if not resp.content:
            self.last_note = "empty body"
            return None
        return RawDocument(
            doi=doi,
            content=resp.content,
            doc_format=route.doc_format or DocFormat.PUBLISHER_XML,
            source_url=route.url,
            route_kind=self.route_kind,
            mimetype=route.mimetype or resp.headers.get("Content-Type"),
        )


class BiorxivFetcher(BaseFetcher):
    """bioRxiv direct-PDF backstop (§6).

    Resolves the latest version via ``api.biorxiv.org/details/biorxiv/{doi}``,
    then pulls ``biorxiv.org/content/{doi}v{ver}.full.pdf``. If the version API
    is unavailable, falls back to the route URL as supplied by resolve.
    """

    route_kind = RouteKind.BIORXIV_PDF

    def fetch(self, doi: str, route: Route, cfg: Config) -> RawDocument | None:
        pdf_url = self._resolve_pdf_url(doi, route, cfg)
        resp = self._get(pdf_url, cfg, accept="application/pdf")
        if resp is None:
            return None
        if not resp.content:
            self.last_note = "empty body"
            return None
        return RawDocument(
            doi=doi,
            content=resp.content,
            doc_format=route.doc_format or DocFormat.PDF,
            source_url=pdf_url,
            route_kind=self.route_kind,
            mimetype=route.mimetype or resp.headers.get("Content-Type") or "application/pdf",
        )

    def _resolve_pdf_url(self, doi: str, route: Route, cfg: Config) -> str:
        """Find the latest bioRxiv version and build its full-text PDF URL (§6)."""
        details_url = f"https://api.biorxiv.org/details/biorxiv/{doi}"
        resp = self._get(details_url, cfg, accept="application/json")
        version: str | None = None
        if resp is not None:
            try:
                payload = resp.json()
            except (ValueError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict):
                collection = payload.get("collection")
                if isinstance(collection, list) and collection:
                    # Latest version is the last entry; coerce to a clean int str.
                    last = collection[-1]
                    if isinstance(last, dict) and last.get("version") is not None:
                        try:
                            version = str(int(str(last["version"]).strip()))
                        except (TypeError, ValueError):
                            version = None
        if version is not None:
            return f"https://www.biorxiv.org/content/{doi}v{version}.full.pdf"
        # Fall back to whatever resolve handed us (still a usable PDF URL).
        return route.url


# Browser-like UA: bioRxiv content sits behind Cloudflare; this is the best
# (still not guaranteed) chance of getting JATS instead of a JS challenge (§6).
_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def biorxiv_details(get_fn, doi: str, cfg: Config) -> dict | None:
    """Return the latest-version bioRxiv ``details`` record (jatsxml/version/abstract).

    ``get_fn(url, cfg, accept=...)`` is a GET helper (a fetcher's ``_get`` or the
    module helper). Returns the last collection entry, or ``None``.
    """
    resp = get_fn(f"https://api.biorxiv.org/details/biorxiv/{doi}", cfg, accept="application/json")
    if resp is None:
        return None
    try:
        payload = resp.json()
    except (ValueError, json.JSONDecodeError):
        return None
    collection = payload.get("collection") if isinstance(payload, dict) else None
    if isinstance(collection, list) and collection and isinstance(collection[-1], dict):
        return collection[-1]
    return None


def _looks_like_jats(content: bytes) -> bool:
    """True if bytes look like real JATS XML, not a Cloudflare/HTML challenge."""
    head = content[:512].lstrip()
    if not head.startswith(b"<"):
        return False
    low = head[:300].lower()
    return b"just a moment" not in content[:400].lower() and not low.startswith(b"<!doctype html") and b"<html" not in low


class BiorxivApiFetcher(BaseFetcher):
    """bioRxiv API JATS (§6): details API → ``jatsxml`` URL → best-effort JATS pull.

    bioRxiv content is Cloudflare-gated, so the jatsxml GET often returns a JS
    challenge; a non-JATS body yields ``None`` and the chain falls through (Europe
    PMC PPR is the primary bioRxiv JATS path). Succeeds where the network isn't
    challenged (and avoids the GROBID dependency entirely).
    """

    route_kind = RouteKind.BIORXIV_JATS

    def fetch(self, doi: str, route: Route, cfg: Config) -> RawDocument | None:
        details = biorxiv_details(self._get, doi, cfg)
        jx = (details or {}).get("jatsxml")
        if not jx:
            self.last_note = "no jatsxml link in bioRxiv details"
            return None
        resp = self._get(jx, cfg, accept="application/xml")
        if resp is None:
            return None
        if not resp.content or not _looks_like_jats(resp.content):
            self.last_note = "200 but not JATS (challenge/HTML body)"
            return None  # Cloudflare challenge / HTML / empty — not usable JATS.
        return RawDocument(
            doi=doi,
            content=resp.content,
            doc_format=DocFormat.JATS_XML,
            source_url=jx,
            route_kind=self.route_kind,
            mimetype="application/xml",
        )


def biorxiv_abstract(doi: str, cfg: Config) -> str | None:
    """Fetch a bioRxiv abstract from the details API — the enrichment fallback (§5).

    Network-tolerant: returns ``None`` on any failure. Used when the embedder CSV
    has no abstract for a 10.1101/ DOI.
    """
    details = biorxiv_details(BaseFetcher()._get, doi, cfg)
    abstract = (details or {}).get("abstract")
    return abstract.strip() if isinstance(abstract, str) and abstract.strip() else None


# --------------------------------------------------------------------------- #
# Orchestrator — cache-first fallback chain + per-host rate limiting (§6)
# --------------------------------------------------------------------------- #

# RouteKind → fetcher class. Both Unpaywall kinds share one fetcher (§6).
_FETCHER_FOR_KIND: dict[RouteKind, type[BaseFetcher]] = {
    RouteKind.EUROPEPMC_JATS: EuropePMCFetcher,
    RouteKind.BIORXIV_JATS: BiorxivApiFetcher,
    RouteKind.UNPAYWALL_PDF: UnpaywallOAFetcher,
    RouteKind.UNPAYWALL_HTML: UnpaywallOAFetcher,
    RouteKind.CROSSREF_TDM: CrossrefTDMFetcher,
    RouteKind.BIORXIV_PDF: BiorxivFetcher,
    # PUBLISHER_TDM is stubbed (§19) — no fetcher; routes of this kind are skipped.
}


class FetchOrchestrator:
    """Cache-first fallback chain over a :class:`ResolvedSource`'s routes (§6).

    Keyed by DOI: a previously fetched DOI never touches the network. On a cold
    DOI it walks ``rs.ranked_routes()`` (priority order), trying the fetcher that
    matches each route's kind; on the first success it caches the blob and
    returns ``(doc, notes)``. A route that yields nothing appends a note and the
    chain continues. Returns ``(None, notes)`` if every route fails.

    Per-host rate limiting: at most one request per ``cfg.min_interval_s`` to a
    given host, tracked here and shared across every fetcher this orchestrator
    instantiates (the dominating cost is this politeness floor, §15).
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        # Last-request wall-clock time per host (§6 rate limiting).
        self._last_request: dict[str, float] = {}
        # Instantiate one fetcher per class, sharing this orchestrator's limiter.
        self._fetchers: dict[RouteKind, BaseFetcher] = {}
        for kind, cls in _FETCHER_FOR_KIND.items():
            # Reuse a single instance per class so dispatch is cheap.
            self._fetchers[kind] = self._fetcher_instance(cls)

    def _fetcher_instance(self, cls: type[BaseFetcher]) -> BaseFetcher:
        """Wrap a fetcher so every HTTP GET it makes passes through the limiter."""
        fetcher = cls()
        orchestrator = self

        original_get = fetcher._get  # bound method of this instance.

        def _rate_limited_get(url: str, cfg: Config, **kwargs):  # type: ignore[no-untyped-def]
            orchestrator._respect_rate_limit(url)
            try:
                return original_get(url, cfg, **kwargs)
            finally:
                orchestrator._mark_request(url)

        fetcher._get = _rate_limited_get  # type: ignore[method-assign]
        return fetcher

    # -- rate limiting ------------------------------------------------------ #

    @staticmethod
    def _host_of(url: str) -> str:
        from urllib.parse import urlparse  # stdlib; local import keeps top clean.

        return (urlparse(url).hostname or "").lower()

    def _respect_rate_limit(self, url: str) -> None:
        """Sleep the remainder of the per-host min interval, if any (§6, §15)."""
        host = self._host_of(url)
        if not host:
            return
        last = self._last_request.get(host)
        if last is None:
            return
        elapsed = time.monotonic() - last
        remaining = self.cfg.min_interval_s - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def _mark_request(self, url: str) -> None:
        host = self._host_of(url)
        if host:
            self._last_request[host] = time.monotonic()

    # -- main entry point --------------------------------------------------- #

    def fetch(self, rs: ResolvedSource) -> tuple[RawDocument | None, list[str]]:
        """Cache-first fetch for one DOI; walk ranked routes on a cold miss (§6)."""
        notes: list[str] = []
        doi = rs.doi
        key = cache_key(doi)
        corpus_dir = self.cfg.corpus_dir

        # 1. Cache-first: a previously fetched DOI never touches the network (§6).
        cached = read_cache(corpus_dir, key)
        if cached is not None:
            content, meta = cached
            doc = self._raw_from_cache(doi, content, meta)
            notes.append(f"cache hit ({key})")
            return doc, notes

        # 2. Cold DOI — walk routes in priority order (most-preferred first, §5).
        routes = rs.ranked_routes()
        if not routes:
            notes.append("no routes to try")
            return None, notes

        for route in routes:
            fetcher = self._fetchers.get(route.kind)
            if fetcher is None:
                # e.g. PUBLISHER_TDM (stubbed, §19) — no impl, skip with a note.
                notes.append(f"{route.kind.value}: no fetcher (skipped)")
                continue
            try:
                doc = fetcher.fetch(doi, route, self.cfg)
            except Exception as exc:  # a fetcher must not crash the chain (§6).
                notes.append(f"{route.kind.value}: error {type(exc).__name__}: {exc}")
                continue
            if doc is None:
                reason = getattr(fetcher, "last_note", None) or "no document"
                notes.append(f"{route.kind.value}: {reason}")
                continue
            # 3. First success → cache the blob then return (§6, §11 raw layer).
            meta = self._meta_for(doc, route)
            try:
                write_cache(corpus_dir, key, doc.content, meta)
                notes.append(f"{route.kind.value}: fetched + cached ({key})")
            except OSError as exc:
                # A cache-write failure must not lose the fetched doc (§6).
                notes.append(f"{route.kind.value}: fetched (cache write failed: {exc})")
            return doc, notes

        notes.append("all routes failed")
        return None, notes

    # -- cache <-> RawDocument round-trip ----------------------------------- #

    @staticmethod
    def _meta_for(doc: RawDocument, route: Route) -> dict:
        """Build the ``.meta`` json sidecar for a fetched doc (§6)."""
        return {
            "doi": doc.doi,
            "doc_format": doc.doc_format.value,
            "source_url": doc.source_url,
            "route_kind": (doc.route_kind.value if doc.route_kind else route.kind.value),
            "mimetype": doc.mimetype,
        }

    @staticmethod
    def _raw_from_cache(doi: str, content: bytes, meta: dict) -> RawDocument:
        """Reconstruct a :class:`RawDocument` from cached bytes + meta (§6).

        Tolerates a sparse/legacy meta dict (defaults to PDF format) so an
        externally-dropped fixture blob still loads.
        """
        fmt_raw = meta.get("doc_format")
        try:
            doc_format = DocFormat(fmt_raw) if fmt_raw else DocFormat.PDF
        except ValueError:
            doc_format = DocFormat.PDF
        rk_raw = meta.get("route_kind")
        route_kind: RouteKind | None
        try:
            route_kind = RouteKind(rk_raw) if rk_raw else None
        except ValueError:
            route_kind = None
        return RawDocument(
            doi=meta.get("doi", doi),
            content=content,
            doc_format=doc_format,
            source_url=meta.get("source_url", ""),
            route_kind=route_kind,
            mimetype=meta.get("mimetype"),
        )
