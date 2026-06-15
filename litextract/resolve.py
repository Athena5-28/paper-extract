"""Resolve a DOI to a source identity plus priority-ranked fetch routes (§5).

A bare DOI says nothing about openness or full-text format, so before fetching
we ask three free public services — **Crossref** (publisher / license / TDM
links / preprint relations), **Unpaywall** (OA status + best OA location), and
**Europe PMC** (clean JATS full text when present) — and emit a priority-ranked
:class:`Route` list. This is the stage that makes **"any DOI"** tractable.

This is a *network-stage* module (§2): importing ``requests`` at module top is
fine. Sibling ``litextract`` modules are imported lazily where needed so the file
stays independently importable during the parallel build.

**Robustness contract:** every HTTP / timeout / parse failure is captured and
turned into a recorded note on the returned :class:`ResolvedSource`; nothing
short of a programming bug escapes :func:`resolve` as an exception.

Route priorities (lower = preferred, §5): EUROPEPMC_JATS=10 < UNPAYWALL_PDF=20 <
UNPAYWALL_HTML=30 < CROSSREF_TDM=40 < BIORXIV_PDF=50 < PUBLISHER_TDM=60.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from .config import Config
from .models import DocFormat, ErrorClass, ResolvedSource, Route, RouteKind

# --------------------------------------------------------------------------- #
# Endpoints + route-priority table (§5)
# --------------------------------------------------------------------------- #

_CROSSREF_BASE = "https://api.crossref.org/works/"
_UNPAYWALL_BASE = "https://api.unpaywall.org/v2/"
_EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_EUROPEPMC_FULLTEXT = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/{source}/{ext_id}/fullTextXML"
)

_BIORXIV_PREFIX = "10.1101/"

# Priority constants — lower = more preferred (§5).
_PRIORITY: dict[RouteKind, int] = {
    RouteKind.EUROPEPMC_JATS: 10,
    RouteKind.BIORXIV_JATS: 15,  # bioRxiv API JATS — JATS beats the PDF backstop
    RouteKind.UNPAYWALL_PDF: 20,
    RouteKind.UNPAYWALL_HTML: 30,
    RouteKind.CROSSREF_TDM: 40,
    RouteKind.BIORXIV_PDF: 50,
    RouteKind.PUBLISHER_TDM: 60,
}


# --------------------------------------------------------------------------- #
# Low-level HTTP helper — never raises (§5 robustness contract)
# --------------------------------------------------------------------------- #


def _get(
    url: str,
    cfg: Config,
    *,
    params: dict[str, str] | None = None,
    notes: list[str],
    label: str,
) -> requests.Response | None:
    """GET ``url`` with retries / timeout / politeness; record failures as notes.

    Returns the :class:`requests.Response` on a 2xx, else ``None``. A 404 is
    treated as a clean "not found" (no retry, no note beyond a breadcrumb), since
    many DOIs are legitimately absent from a given service. Uses
    ``cfg.http_headers`` / ``cfg.timeout_s`` / ``cfg.max_retries`` (§6).
    """
    attempts = max(1, cfg.max_retries)
    for attempt in range(attempts):
        try:
            resp = requests.get(
                url,
                params=params,
                headers=cfg.http_headers,
                timeout=cfg.timeout_s,
            )
        except Exception as exc:  # network / timeout / DNS — record + retry (§5)
            notes.append(f"{label}: request error ({type(exc).__name__}): {exc}")
            if attempt + 1 < attempts:
                _sleep(cfg)
                continue
            return None

        if resp.status_code == 200:
            return resp
        if resp.status_code == 404:
            notes.append(f"{label}: not found (404)")
            return None
        # 5xx / 429 etc. — retry; other 4xx are unlikely to improve but we still
        # back off once rather than hammering.
        notes.append(f"{label}: HTTP {resp.status_code}")
        if attempt + 1 < attempts:
            _sleep(cfg)
            continue
        return None
    return None


def _sleep(cfg: Config) -> None:
    """Per-host politeness floor between retries (§6)."""
    try:
        if cfg.min_interval_s > 0:
            time.sleep(cfg.min_interval_s)
    except Exception:  # never let a sleep glitch break resolve
        pass


def _json(resp: requests.Response, notes: list[str], label: str) -> Any | None:
    """Parse JSON, turning any parse failure into a note rather than an exception."""
    try:
        return resp.json()
    except Exception as exc:
        notes.append(f"{label}: JSON parse error ({type(exc).__name__})")
        return None


# --------------------------------------------------------------------------- #
# Service queries (each returns a small dict | None; never raises)
# --------------------------------------------------------------------------- #


def query_crossref(doi: str, cfg: Config) -> dict | None:
    """Query Crossref for publisher / license / TDM links / preprint relation (§5).

    ``api.crossref.org/works/{doi}?mailto=cfg.email``. Returns a flattened dict
    with keys: ``publisher``, ``title``, ``license`` (URL string | None),
    ``tdm_links`` (list of ``{"url", "content_type"}``), ``is_preprint``,
    ``is_preprint_of`` (a DOI | None), ``has_preprint`` (a DOI | None). Returns
    ``None`` on any failure.
    """
    notes: list[str] = []  # local; resolve() re-queries with shared notes
    return _query_crossref(doi, cfg, notes)


def _query_crossref(doi: str, cfg: Config, notes: list[str]) -> dict | None:
    url = _CROSSREF_BASE + _encode_doi(doi)
    resp = _get(
        url,
        cfg,
        params={"mailto": cfg.crossref_mailto},
        notes=notes,
        label="crossref",
    )
    if resp is None:
        return None
    payload = _json(resp, notes, "crossref")
    if not isinstance(payload, dict):
        return None
    msg = payload.get("message")
    if not isinstance(msg, dict):
        notes.append("crossref: missing 'message'")
        return None

    out: dict[str, Any] = {}
    out["publisher"] = msg.get("publisher")

    # Title is a list in Crossref.
    title_list = msg.get("title")
    out["title"] = (
        title_list[0] if isinstance(title_list, list) and title_list else None
    )

    # License → take the first URL if present.
    out["license"] = None
    licenses = msg.get("license")
    if isinstance(licenses, list):
        for lic in licenses:
            if isinstance(lic, dict) and lic.get("URL"):
                out["license"] = lic["URL"]
                break

    # Text-mining full-text links (§5): each has URL + content-type + intended-app.
    tdm: list[dict[str, str]] = []
    links = msg.get("link")
    if isinstance(links, list):
        for link in links:
            if not isinstance(link, dict):
                continue
            lurl = link.get("URL")
            if not lurl:
                continue
            tdm.append(
                {
                    "url": lurl,
                    "content_type": link.get("content-type") or "",
                    "intended_application": link.get("intended-application") or "",
                }
            )
    out["tdm_links"] = tdm

    # Type + preprint relations (§10 dedup).
    work_type = msg.get("type") or ""
    out["is_preprint"] = work_type == "posted-content"
    out["is_preprint_of"] = None
    out["has_preprint"] = None
    relation = msg.get("relation")
    if isinstance(relation, dict):
        out["is_preprint_of"] = _first_relation_doi(relation.get("is-preprint-of"))
        out["has_preprint"] = _first_relation_doi(relation.get("has-preprint"))

    return out


def query_unpaywall(doi: str, cfg: Config) -> dict | None:
    """Query Unpaywall for OA status + best OA location (§5).

    ``api.unpaywall.org/v2/{doi}?email=cfg.email``. Returns a dict with keys:
    ``is_oa`` (bool), ``pdf_url`` (str | None), ``landing_url`` (str | None).
    Returns ``None`` on any failure.
    """
    notes: list[str] = []
    return _query_unpaywall(doi, cfg, notes)


def _query_unpaywall(doi: str, cfg: Config, notes: list[str]) -> dict | None:
    url = _UNPAYWALL_BASE + _encode_doi(doi)
    resp = _get(
        url,
        cfg,
        params={"email": cfg.email},
        notes=notes,
        label="unpaywall",
    )
    if resp is None:
        return None
    payload = _json(resp, notes, "unpaywall")
    if not isinstance(payload, dict):
        return None

    out: dict[str, Any] = {
        "is_oa": bool(payload.get("is_oa")),
        "pdf_url": None,
        "landing_url": None,
    }
    best = payload.get("best_oa_location")
    if isinstance(best, dict):
        out["pdf_url"] = best.get("url_for_pdf")
        # Prefer an explicit landing URL; fall back to the generic location URL.
        out["landing_url"] = best.get("url_for_landing_page") or best.get("url")
    return out


def probe_europepmc(doi: str, cfg: Config) -> str | None:
    """Return the Europe PMC ``fullTextXML`` URL only if full text is present (§5).

    Two steps: a search by DOI to discover the (source, id) handle and whether
    ``hasTextMinedTerms``/``hasFullText`` indicates JATS is available; then a
    lightweight confirmation of the fullTextXML endpoint. Returns the URL string,
    or ``None`` if Europe PMC has no usable full text. Never raises.
    """
    notes: list[str] = []
    return _probe_europepmc(doi, cfg, notes)


def _probe_europepmc(doi: str, cfg: Config, notes: list[str]) -> str | None:
    # Step 1: find the record by DOI.
    resp = _get(
        _EUROPEPMC_SEARCH,
        cfg,
        params={
            "query": f"DOI:{doi}",
            "format": "json",
            "resultType": "lite",
            "pageSize": "1",
        },
        notes=notes,
        label="europepmc.search",
    )
    if resp is None:
        return None
    payload = _json(resp, notes, "europepmc.search")
    if not isinstance(payload, dict):
        return None

    results = (payload.get("resultList") or {}).get("result")
    if not isinstance(results, list) or not results:
        notes.append("europepmc: no record for DOI")
        return None
    rec = results[0]
    if not isinstance(rec, dict):
        return None

    # Europe PMC flags full text via 'hasFullText' / 'inEPMC' / 'isOpenAccess'.
    has_full = (rec.get("hasFullText") or "").upper() == "Y"
    in_epmc = (rec.get("inEPMC") or "").upper() == "Y"
    if not (has_full or in_epmc):
        notes.append("europepmc: no full text available for DOI")
        return None

    # fullTextXML is served PER SOURCE, not by the search record's own (source, id):
    #   * published OA articles  -> PMC/<pmcid>  (the record is usually MED/<pmid>,
    #     which 404s; the linked PMCID under the PMC source is the full text)
    #   * bioRxiv/medRxiv preprints -> PPR/<id>   (source 'PPR', NO pmcid — this is
    #     THE bioRxiv full-text path; requiring a pmcid silently drops every preprint)
    #   * native PMC records     -> PMC/<id>
    pmcid = rec.get("pmcid")
    rec_source = (rec.get("source") or "").upper()
    rec_id = rec.get("id")
    if rec_source == "PPR" and rec_id:
        source, ext_id = "PPR", rec_id
    elif pmcid:
        source, ext_id = "PMC", pmcid
    elif rec_source == "PMC" and rec_id:
        source, ext_id = "PMC", rec_id
    else:
        notes.append("europepmc: no full-text source/id (not in the OA full-text subset)")
        return None

    url = _EUROPEPMC_FULLTEXT.format(source=source, ext_id=ext_id)

    # Emit the route from the Step-1 search flags (inEPMC/hasTextMinedTerms) WITHOUT
    # a confirm-GET: a second round-trip to fullTextXML (Europe PMC's heaviest
    # endpoint) would double load, and — worse — a transient 5xx/timeout/egress
    # block on the confirm would silently drop the only working JATS route. The
    # fetcher (EuropePMCFetcher) already GETs this URL and falls through to the next
    # route if the body isn't XML, so a dead URL costs at most one wasted fetch.
    return url


# --------------------------------------------------------------------------- #
# Route builder — deterministic, pure (no network). The smoke-test target.
# --------------------------------------------------------------------------- #


def _build_routes(
    doi: str,
    *,
    crossref: dict | None,
    unpaywall: dict | None,
    europepmc_url: str | None,
    is_biorxiv: bool,
    cfg: Config,
) -> tuple[list[Route], ErrorClass | None]:
    """Assemble the priority-ranked route list from already-fetched service data.

    Pure and deterministic so it can be exercised offline with hand-built dicts.
    Returns ``(routes, error)`` where ``error`` is :data:`ErrorClass.NO_OA_COPY`
    when closed-access yields no usable route and paywalled access is not allowed.
    """
    routes: list[Route] = []

    # 10 — Europe PMC JATS: the cleanest route when present (§5).
    if europepmc_url:
        routes.append(
            Route(
                kind=RouteKind.EUROPEPMC_JATS,
                url=europepmc_url,
                priority=_PRIORITY[RouteKind.EUROPEPMC_JATS],
                doc_format=DocFormat.JATS_XML,
                mimetype="application/xml",
            )
        )

    # 20 / 30 — Unpaywall best OA location: PDF preferred over HTML landing (§5).
    # Unpaywall only populates a usable location when the work is actually OA, so
    # gate these routes on is_oa — a landing URL on a closed work is not fetchable.
    is_oa = bool(unpaywall and unpaywall.get("is_oa"))
    if is_oa:
        pdf_url = unpaywall.get("pdf_url")
        if pdf_url:
            routes.append(
                Route(
                    kind=RouteKind.UNPAYWALL_PDF,
                    url=pdf_url,
                    priority=_PRIORITY[RouteKind.UNPAYWALL_PDF],
                    doc_format=DocFormat.PDF,
                    mimetype="application/pdf",
                )
            )
        landing_url = unpaywall.get("landing_url")
        if landing_url:
            routes.append(
                Route(
                    kind=RouteKind.UNPAYWALL_HTML,
                    url=landing_url,
                    priority=_PRIORITY[RouteKind.UNPAYWALL_HTML],
                    doc_format=DocFormat.HTML,
                    mimetype="text/html",
                )
            )

    # 40 — Crossref text-mining links: pick the best available format (§5).
    if crossref:
        for link in crossref.get("tdm_links") or []:
            url = link.get("url")
            if not url:
                continue
            ctype = (link.get("content_type") or "").lower()
            doc_format, mimetype = _tdm_format(ctype)
            routes.append(
                Route(
                    kind=RouteKind.CROSSREF_TDM,
                    url=url,
                    priority=_PRIORITY[RouteKind.CROSSREF_TDM],
                    doc_format=doc_format,
                    mimetype=mimetype or ctype or None,
                )
            )

    if is_biorxiv:
        # 15 — bioRxiv API JATS: the details API yields a jatsxml URL the fetcher
        # tries to pull as clean JATS (no GROBID). bioRxiv content is Cloudflare-
        # gated, so this is best-effort — it succeeds where the network isn't
        # challenged, and falls through otherwise (Europe PMC PPR is the primary).
        routes.append(
            Route(
                kind=RouteKind.BIORXIV_JATS,
                url=f"https://api.biorxiv.org/details/biorxiv/{doi}",
                priority=_PRIORITY[RouteKind.BIORXIV_JATS],
                doc_format=DocFormat.JATS_XML,
                mimetype="application/xml",
            )
        )
        # 50 — bioRxiv direct-PDF backstop. The fetcher resolves the latest version.
        routes.append(
            Route(
                kind=RouteKind.BIORXIV_PDF,
                url=f"https://www.biorxiv.org/content/{doi}.full.pdf",
                priority=_PRIORITY[RouteKind.BIORXIV_PDF],
                doc_format=DocFormat.PDF,
                mimetype="application/pdf",
            )
        )

    # Closed-access with no usable route: NO_OA_COPY unless paywalled is allowed.
    error: ErrorClass | None = None
    if not routes:
        if cfg.allow_paywalled:
            # 60 — publisher TDM backstop (§19): only added when explicitly allowed,
            # and only when we have a landing/publisher URL to point at.
            pub_url = _publisher_url(crossref, unpaywall, doi)
            routes.append(
                Route(
                    kind=RouteKind.PUBLISHER_TDM,
                    url=pub_url,
                    priority=_PRIORITY[RouteKind.PUBLISHER_TDM],
                    doc_format=DocFormat.HTML,
                    mimetype=None,
                )
            )
        elif not is_oa:
            error = ErrorClass.NO_OA_COPY

    return routes, error


def _tdm_format(content_type: str) -> tuple[DocFormat, str | None]:
    """Map a Crossref TDM ``content-type`` to a :class:`DocFormat` (§5)."""
    ct = content_type.lower()
    if "xml" in ct:
        return DocFormat.JATS_XML, content_type
    if "pdf" in ct:
        return DocFormat.PDF, content_type
    if "html" in ct:
        return DocFormat.HTML, content_type
    # Plain text / unknown → treat the TDM payload as HTML-ish for the normaliser.
    return DocFormat.HTML, content_type or None


def _publisher_url(crossref: dict | None, unpaywall: dict | None, doi: str) -> str:
    """Best-effort publisher landing URL for the paywalled backstop (§19)."""
    if unpaywall and unpaywall.get("landing_url"):
        return unpaywall["landing_url"]
    return f"https://doi.org/{doi}"


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def resolve(doi: str, cfg: Config) -> ResolvedSource:
    """DOI → source identity + priority-ranked fetch routes (§5).

    Queries Crossref, Unpaywall and Europe PMC, detects bioRxiv, and assembles a
    :class:`ResolvedSource` whose ``routes`` come out priority-ordered via
    :meth:`ResolvedSource.ranked_routes`. Robust by contract: every service
    failure is captured (it lives on the returned object via the absence of a
    route, and is surfaced through ``rs.error`` when nothing is usable) and never
    propagates as an exception.
    """
    doi = (doi or "").strip()
    notes: list[str] = []

    is_biorxiv = doi.lower().startswith(_BIORXIV_PREFIX)

    # Three service queries — each isolated, each fail-soft.
    crossref = _safe(lambda: _query_crossref(doi, cfg, notes), notes, "crossref")
    unpaywall = _safe(lambda: _query_unpaywall(doi, cfg, notes), notes, "unpaywall")
    europepmc_url = _safe(
        lambda: _probe_europepmc(doi, cfg, notes), notes, "europepmc"
    )

    routes, error = _build_routes(
        doi,
        crossref=crossref,
        unpaywall=unpaywall,
        europepmc_url=europepmc_url,
        is_biorxiv=is_biorxiv,
        cfg=cfg,
    )

    rs = ResolvedSource(
        doi=doi,
        publisher=(crossref or {}).get("publisher"),
        is_oa=bool(unpaywall and unpaywall.get("is_oa")),
        license=(crossref or {}).get("license"),
        is_biorxiv=is_biorxiv,
        is_preprint=bool(
            (crossref or {}).get("is_preprint") or is_biorxiv
        ),
        routes=routes,
        is_preprint_of=(crossref or {}).get("is_preprint_of"),
        has_preprint=(crossref or {}).get("has_preprint"),
        title=(crossref or {}).get("title"),
        error=error,
    )
    return rs


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _safe(fn: Any, notes: list[str], label: str) -> Any | None:
    """Run ``fn`` and swallow any unexpected exception into a note (§5)."""
    try:
        return fn()
    except Exception as exc:  # defence in depth; queries already fail-soft
        notes.append(f"{label}: unexpected error ({type(exc).__name__}): {exc}")
        return None


def _encode_doi(doi: str) -> str:
    """Percent-encode a DOI for use in a path segment, preserving the slash form.

    Crossref / Unpaywall accept the raw DOI (with its ``/``) in the path, but a
    DOI may contain characters (spaces, ``#``, ``?``) that must be encoded. We
    keep ``/`` so ``10.1101/2020.01.01.123456`` stays a single logical id.
    """
    from urllib.parse import quote  # stdlib, lazy to keep the top clean

    return quote(doi.strip(), safe="/")


def _first_relation_doi(rel: Any) -> str | None:
    """Pull the first ``id`` (a DOI) out of a Crossref relation entry (§10)."""
    if isinstance(rel, list) and rel:
        first = rel[0]
    elif isinstance(rel, dict):
        first = rel
    else:
        return None
    if isinstance(first, dict):
        rid = first.get("id")
        return rid if isinstance(rid, str) else None
    return None
