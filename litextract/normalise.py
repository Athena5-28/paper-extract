"""Raw bytes → a common :class:`SectionedDoc` (§7).

Normalisation makes everything downstream source-agnostic. The workhorse is
:class:`JATSNormaliser` — pure ``lxml``, offline-testable, no network deps —
because Europe PMC and most PMC-mirrored OA articles are JATS. PDF/HTML
normalisation is interface-complete but defers to GROBID/Docling backends on
Minerva (§7, §18); without a backend it raises :class:`NormaliseNeedsBackend`
clearly rather than silently, keeping heavy/native deps off the test surface.

**Critical preserved fix (§7, §14):** text extraction recurses with *element
separators*, never ``''.join(itertext())``. Adjacent table cells
``<td>filament</td><td>8ABC</td>`` must become ``filament 8ABC`` (with a space),
not ``filament8ABC`` — the fused form hides ``8ABC`` from the ``\\b``-anchored
extraction regex (§8).
"""

from __future__ import annotations

import re

from lxml import etree

# models/config already exist — top-level import is fine (§ global rules).
from .models import (
    DocFormat,
    RawDocument,
    Section,
    SectionedDoc,
    SuppLink,
)

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class NormaliseNeedsBackend(Exception):
    """PDF/HTML normalisation requires a GROBID/Docling backend (§7, §18).

    Raised explicitly (not silently) so PDF-only DOIs fail loudly and the heavy
    native backends stay out of the offline test surface.
    """


# --------------------------------------------------------------------------- #
# Namespace + whitespace helpers (§7)
# --------------------------------------------------------------------------- #

# Collapse any run of whitespace (incl. newlines from pretty-printed XML) to a
# single space — part of the preserved element-separator fix (§7, §14).
_WS_RE = re.compile(r"\s+")


def _localname(tag: object) -> str:
    """Return the namespace-stripped local name of an element tag (§7).

    JATS lives under namespaces (and ``xlink:href`` under the XLink namespace);
    stripping the ``{uri}`` prefix makes ``article-title`` / ``href`` reachable
    whether or not the source declared namespaces.
    """
    if not isinstance(tag, str):  # comments / PIs have callable tags
        return ""
    return tag.rsplit("}", 1)[-1]


def _attr(el: etree._Element, name: str) -> str | None:
    """Look up an attribute by *local* name, ignoring any namespace (§7).

    Lets ``xlink:href`` be read as ``href`` regardless of namespace prefixing.
    """
    for key, value in el.attrib.items():
        if _localname(key) == name:
            return value
    return None


def _collapse(text: str) -> str:
    """Collapse whitespace runs and strip (§7, §14)."""
    return _WS_RE.sub(" ", text).strip()


def _text(el: etree._Element) -> str:
    """Recursively extract text with ELEMENT SEPARATORS (§7, §14 preserved fix).

    Never ``''.join(itertext())``: that fuses adjacent cells
    (``<td>filament</td><td>8ABC</td>`` → ``filament8ABC``) and hides ``8ABC``
    from the ``\\b``-anchored regex (§8). Instead we walk the tree, joining each
    node's own text and its children's text with whitespace, then collapse runs
    of whitespace to single spaces.
    """
    parts: list[str] = []
    _gather(el, parts)
    return _collapse(" ".join(p for p in parts if p))


def _gather(el: etree._Element, parts: list[str]) -> None:
    """Append element text/tail fragments into ``parts`` with separators (§7)."""
    if not isinstance(el.tag, str):  # skip comments / processing instructions
        if el.tail:
            parts.append(el.tail)
        return
    if el.text:
        parts.append(el.text)
    for child in el:
        _gather(child, parts)
    if el.tail:
        parts.append(el.tail)


# --------------------------------------------------------------------------- #
# Heading → controlled vocab (§7)
# --------------------------------------------------------------------------- #


def _map_heading(title: str | None) -> str:
    """Map a raw ``<sec>`` heading onto :data:`SECTION_VOCAB` (§7).

    Unrecognised headings become ``"other"``.
    """
    if not title:
        return "other"
    t = title.strip().lower()
    # Order matters: check the more specific data-availability phrasings first.
    if (
        "data availability" in t
        or "availability of data" in t
        or "data and code availability" in t
    ):
        return "data_availability"
    if t.startswith("introduction") or t.startswith("background"):
        return "introduction"
    if t.startswith("result"):
        return "results"
    if t.startswith("method") or t.startswith("material"):
        return "methods"  # 'Material and methods' (singular) and 'Materials and methods'
    if t.startswith("discussion") or t.startswith("conclusion"):
        return "discussion"
    return "other"


# --------------------------------------------------------------------------- #
# JATS
# --------------------------------------------------------------------------- #


class JATSNormaliser:
    """JATS XML → :class:`SectionedDoc` (pure ``lxml``, offline-testable) (§7)."""

    def normalise(self, raw: RawDocument) -> SectionedDoc:
        """Parse JATS bytes into a source-agnostic :class:`SectionedDoc` (§7).

        Pulls the article title, the abstract, every body ``<sec>`` (recursing
        nested sections), ``<table-wrap>`` / ``<fig>`` blocks, and harvests
        ``<supplementary-material>`` / ``<media>`` ``xlink:href`` pointers into
        :attr:`SectionedDoc.supplementary` (the §9 discovery surface, zero
        scraping).
        """
        doc = SectionedDoc(doi=raw.doi, format=raw.doc_format, backend_used="jats")

        # Recover from minor malformation; resolve entities off for safety.
        # Empty/garbage content must not crash normalisation (§7): a failed or
        # truncated fetch returns an empty SectionedDoc, not an exception.
        parser = etree.XMLParser(recover=True, resolve_entities=False)
        try:
            root = etree.fromstring(raw.content, parser=parser)
        except etree.XMLSyntaxError:
            return doc
        if root is None:
            return doc

        # -- title (first <article-title>) ------------------------------- #
        for el in root.iter():
            if _localname(el.tag) == "article-title":
                title = _text(el)
                if title:
                    doc.title = title
                break

        # -- abstract ---------------------------------------------------- #
        for el in root.iter():
            if _localname(el.tag) == "abstract":
                text = _text(el)
                if text:
                    doc.sections.append(
                        Section(name="abstract", raw_title="Abstract", text=text)
                    )
                break  # first abstract only (skip e.g. graphical-abstract dupes)

        # -- body sections + tables/figures ------------------------------ #
        body = self._find_first(root, "body")
        if body is not None:
            for child in body:
                self._walk_block(child, doc)
        else:
            # Some publisher XML omits <body>; fall back to top-level <sec>s.
            for el in root:
                if _localname(el.tag) in ("sec", "table-wrap", "fig"):
                    self._walk_block(el, doc)

        # -- supplementary material (whole tree; may sit in <back>) ------ #
        self._harvest_supplementary(root, doc)

        return doc

    # -- internals ------------------------------------------------------- #

    @staticmethod
    def _find_first(root: etree._Element, local: str) -> etree._Element | None:
        for el in root.iter():
            if _localname(el.tag) == local:
                return el
        return None

    def _walk_block(self, el: etree._Element, doc: SectionedDoc) -> None:
        """Turn one body-level element into Section(s), recursing nested secs."""
        local = _localname(el.tag)
        if local == "sec":
            self._emit_sec(el, doc)
        elif local == "table-wrap":
            doc.sections.append(self._table_section(el))
        elif local == "fig":
            doc.sections.append(self._figure_section(el))
        # other body-level nodes (e.g. stray <p>) are ignored at top level;
        # their text is captured by enclosing <sec> handling.

    def _emit_sec(self, sec: etree._Element, doc: SectionedDoc) -> None:
        """Emit a Section for this <sec>'s own prose, then recurse children."""
        # Heading: first direct-child <title>.
        raw_title = None
        for child in sec:
            if _localname(child.tag) == "title":
                raw_title = _text(child)
                break

        name = _map_heading(raw_title)

        # This section's own prose = its non-structural direct children
        # (paragraphs, lists, etc.) — NOT nested <sec>/<table-wrap>/<fig>,
        # which are emitted as their own sections.
        own_parts: list[str] = []
        for child in sec:
            cl = _localname(child.tag)
            if cl in ("sec", "table-wrap", "fig", "title"):
                continue
            txt = _text(child)
            if txt:
                own_parts.append(txt)
        own_text = _collapse(" ".join(own_parts))
        if own_text:
            doc.sections.append(
                Section(name=name, raw_title=raw_title, text=own_text)
            )

        # Recurse: nested <sec>, plus tables/figures anywhere inside this sec.
        for child in sec:
            cl = _localname(child.tag)
            if cl == "sec":
                self._emit_sec(child, doc)
            elif cl == "table-wrap":
                doc.sections.append(self._table_section(child))
            elif cl == "fig":
                doc.sections.append(self._figure_section(child))

    def _caption_title(self, el: etree._Element) -> str | None:
        """label + caption-title heading for a table/figure (§7)."""
        label = None
        cap_title = None
        for child in el:
            cl = _localname(child.tag)
            if cl == "label" and label is None:
                label = _text(child)
            elif cl == "caption":
                for grand in child.iter():
                    if _localname(grand.tag) == "title":
                        cap_title = _text(grand)
                        break
        pieces = [p for p in (label, cap_title) if p]
        return _collapse(". ".join(pieces)) or None

    def _table_section(self, el: etree._Element) -> Section:
        """<table-wrap> → Section(name='table'): caption title + body text (§7)."""
        raw_title = self._caption_title(el)
        # Body text of the actual <table>, cells separated (preserved fix §14).
        body_parts: list[str] = []
        for child in el:
            cl = _localname(child.tag)
            if cl in ("label", "caption"):
                continue  # already in raw_title
            txt = _text(child)
            if txt:
                body_parts.append(txt)
        body_text = _collapse(" ".join(body_parts))
        # Include the caption title in the section text too, so cues like
        # "PDB accessions" are visible to the cue-gated extractor (§8).
        text_pieces = [p for p in (raw_title, body_text) if p]
        text = _collapse(" ".join(text_pieces))
        return Section(name="table", raw_title=raw_title, text=text)

    def _figure_section(self, el: etree._Element) -> Section:
        """<fig> → Section(name='figure'): caption title + caption text (§7)."""
        raw_title = self._caption_title(el)
        body_parts: list[str] = []
        for child in el:
            cl = _localname(child.tag)
            if cl == "label":
                continue
            txt = _text(child)
            if txt:
                body_parts.append(txt)
        text = _collapse(" ".join(body_parts)) or (raw_title or "")
        return Section(name="figure", raw_title=raw_title, text=text)

    def _harvest_supplementary(self, root: etree._Element, doc: SectionedDoc) -> None:
        """<supplementary-material>/<media> xlink:href → SuppLink list (§7, §9).

        Discovery surface for §9 with zero scraping. label from <label>/caption
        title; mimetype from mimetype/mime-subtype attrs; content_type from the
        content-type attr.
        """
        for sm in root.iter():
            if _localname(sm.tag) != "supplementary-material":
                continue
            sm_label = self._caption_title(sm)
            sm_content_type = _attr(sm, "content-type")
            sm_mimetype = self._mimetype(sm)

            # Collect <media> children (and any href on the sm itself).
            media_seen = False
            for media in sm.iter():
                if _localname(media.tag) != "media":
                    continue
                href = _attr(media, "href")
                if not href:
                    continue
                media_seen = True
                doc.supplementary.append(
                    SuppLink(
                        href=href,
                        label=sm_label,
                        mimetype=self._mimetype(media) or sm_mimetype,
                        content_type=sm_content_type,
                    )
                )
            # Fallback: href directly on <supplementary-material>, no <media>.
            if not media_seen:
                href = _attr(sm, "href")
                if href:
                    doc.supplementary.append(
                        SuppLink(
                            href=href,
                            label=sm_label,
                            mimetype=sm_mimetype,
                            content_type=sm_content_type,
                        )
                    )

    @staticmethod
    def _mimetype(el: etree._Element) -> str | None:
        """Reconstruct ``type/subtype`` from mimetype + mime-subtype attrs (§7)."""
        mime = _attr(el, "mimetype")
        sub = _attr(el, "mime-subtype")
        if mime and sub:
            return f"{mime}/{sub}"
        return mime or sub or None


# --------------------------------------------------------------------------- #
# PDF / HTML — interface-complete, backend-deferred (§7, §18)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# GROBID PDF backend (§7) — PDF bytes → TEI XML → SectionedDoc
# --------------------------------------------------------------------------- #

_TEI_LEAD_NUM = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s*")  # strip "3.1 " section numbering
GROBID_TIMEOUT_S = 60.0


def _grobid_process(pdf_bytes: bytes, grobid_url: str, timeout: float) -> bytes | None:
    """POST a PDF to GROBID's full-text endpoint; return TEI XML bytes or ``None``.

    Lazy ``requests`` import keeps this module offline-importable; any connection
    error / non-200 / empty body yields ``None`` so the caller raises
    :class:`NormaliseNeedsBackend` rather than crashing.
    """
    import requests  # lazy: offline surface stays network-free

    url = grobid_url.rstrip("/") + "/api/processFulltextDocument"
    try:
        resp = requests.post(
            url,
            files={"input": ("document.pdf", pdf_bytes, "application/pdf")},
            data={"consolidateHeader": "0", "segmentSentences": "0"},
            timeout=timeout,
        )
    except Exception:
        return None
    if resp.status_code != 200 or not resp.content:
        return None
    return resp.content


def _parse_tei(tei: bytes, doi: str) -> SectionedDoc:
    """Parse GROBID TEI XML into a :class:`SectionedDoc` (§7).

    Reuses the namespace-stripping + element-separated text extraction the JATS
    path uses, so TEI table cells stay separated (the §14 preserved fix applies
    here too). Maps ``<div><head>`` headings (numbering stripped) onto the vocab.
    """
    try:
        root = etree.fromstring(tei)
    except (etree.XMLSyntaxError, ValueError):
        return SectionedDoc(doi=doi, format=DocFormat.PDF, title=None)

    sections: list[Section] = []
    title: str | None = None
    for el in root.iter():
        if _localname(el.tag) == "title":
            t = _text(el)
            if t:
                title = t
                break
    for el in root.iter():
        if _localname(el.tag) == "abstract":
            txt = _text(el)
            if txt:
                sections.append(Section(name="abstract", raw_title="Abstract", text=txt))
            break

    body = next((el for el in root.iter() if _localname(el.tag) == "body"), None)
    if body is not None:
        for el in body.iter():
            local = _localname(el.tag)
            if local == "div":
                head = next(
                    (_text(c) for c in el if _localname(c.tag) == "head"), None
                )
                clean = _TEI_LEAD_NUM.sub("", head) if head else head
                paras = [_text(c) for c in el if _localname(c.tag) == "p"]
                text = _WS_RE.sub(" ", " ".join(p for p in paras if p)).strip()
                if text:
                    sections.append(
                        Section(name=_map_heading(clean), raw_title=head, text=text)
                    )
            elif local == "figure":
                is_table = any(_localname(d.tag) == "table" for d in el.iter())
                txt = _text(el)
                if txt:
                    sections.append(
                        Section(name="table" if is_table else "figure",
                                raw_title=None, text=txt)
                    )
    return SectionedDoc(doi=doi, format=DocFormat.PDF, title=title, sections=sections)


# --------------------------------------------------------------------------- #
# Text-only fallback (§7) — lower fidelity than GROBID/JATS: raw text, headings
# detected heuristically. Used so a fetched PDF/HTML is at least full-text-scanned
# instead of dropping to abstract-only.
# --------------------------------------------------------------------------- #

# Anchored to the whole line (+ optional leading number, trailing colon) so a
# standalone heading splits but a paragraph that merely STARTS with a heading word
# (e.g. "Background prose…") does not.
_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s+)?("
    r"introduction|background|results?(?: and discussion)?|materials? and methods|"
    r"methods?|materials?|experimental procedures|discussion|conclusions?|"
    r"data availability(?: statement)?|availability of data|data and code availability|"
    r"accession(?:s| codes?| numbers?)?|references|bibliography|abstract)\s*:?\s*$",
    re.IGNORECASE,
)


def _pdf_text(pdf_bytes: bytes) -> str:
    """Extract raw text from a PDF via ``pypdf`` (lazy import). '' on any failure."""
    try:
        import io

        from pypdf import PdfReader  # lazy optional dep (§18)
    except Exception:
        return ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join((p.extract_text() or "") for p in reader.pages).strip()
    except Exception:
        return ""


def _html_text(html_bytes: bytes) -> str:
    """Extract visible text from HTML via ``lxml`` (drops script/style). '' on failure."""
    try:
        root = etree.HTML(html_bytes)
    except (etree.XMLSyntaxError, ValueError):
        return ""
    if root is None:
        return ""
    for el in root.iter():
        if _localname(el.tag) in ("script", "style"):
            el.text = None
            el.tail = None
    parts: list[str] = []
    _gather(root, parts)
    return _WS_RE.sub(" ", " ".join(parts)).strip()


def _split_text_into_sections(text: str) -> list[Section]:
    """Split flat document text into vocab-mapped sections by heuristic headings (§7).

    Short lines matching a known section heading start a new section; everything
    else accumulates. Falls back to a single ``other`` section. Imperfect, but it
    lets the §8 cue-gating + §14 section weighting work on full text.
    """
    sections: list[Section] = []
    name, title, buf = "other", None, []

    def _flush() -> None:
        body = _WS_RE.sub(" ", " ".join(buf)).strip()
        if body:
            sections.append(Section(name=name, raw_title=title, text=body))

    for line in text.split("\n"):
        stripped = line.strip()
        m = _HEADING_RE.match(stripped) if 0 < len(stripped) < 60 else None
        if m:
            _flush()
            buf = []
            title, name = stripped, _map_heading(stripped)
        else:
            buf.append(line)
    _flush()
    if not sections:
        body = _WS_RE.sub(" ", text).strip()
        if body:
            sections = [Section(name="other", raw_title=None, text=body)]
    return sections


class PDFNormaliser:
    """PDF → :class:`SectionedDoc` via a GROBID / text backend (§7, §18).

    Backends:
      * ``"grobid"`` — POST the PDF to a GROBID server (``grobid_url``, else
        ``$GROBID_URL``, default ``http://localhost:8070``) and parse the TEI.
        Raises :class:`NormaliseNeedsBackend` if GROBID is unreachable.
      * ``"text"`` (``pypdf``) — no-server, lower-fidelity raw-text + heuristic
        section split.
      * ``"auto"`` — **prefer GROBID's clean sections, but gracefully fall back
        to the text backend** when the GROBID server is unreachable / returns no
        TEI, instead of dropping the whole PDF. The chosen backend is recorded on
        :attr:`SectionedDoc.backend_used` so a run can surface the fallback (§7).

    Without any backend it raises :class:`NormaliseNeedsBackend` clearly, not
    silently.
    """

    def __init__(
        self, backend: str | None = None, grobid_url: str | None = None,
        timeout: float = GROBID_TIMEOUT_S,
    ) -> None:
        self.backend = backend
        self.timeout = timeout
        if grobid_url is None:
            import os

            grobid_url = os.environ.get("GROBID_URL", "http://localhost:8070")
        self.grobid_url = grobid_url

    def normalise(self, raw: RawDocument) -> SectionedDoc:
        backend = (self.backend or "").lower()
        if not backend:
            raise NormaliseNeedsBackend(
                "PDF normalisation requires a backend (set Config.pdf_backend='grobid' "
                "or 'auto' with a GROBID server / $GROBID_URL, or 'text' for the "
                "no-server pypdf fallback); PDF-only DOIs fail explicitly without "
                "one (§7, §18)."
            )

        # 'grobid' or 'auto': try the GROBID server first for clean TEI sections.
        if backend in ("grobid", "auto"):
            tei = _grobid_process(raw.content, self.grobid_url, self.timeout)
            if tei:
                doc = _parse_tei(tei, raw.doi)
                doc.backend_used = "grobid"
                return doc
            if backend == "grobid":
                # Strict GROBID: fail loud (caller chose GROBID explicitly).
                raise NormaliseNeedsBackend(
                    f"GROBID at {self.grobid_url} was unreachable or returned no TEI "
                    "(start it, set $GROBID_URL, or use pdf_backend='auto' to fall "
                    "back to the text backend); §7."
                )
            # 'auto': GROBID is down → fall through to the text backend below.

        if backend in ("auto", "text", "pypdf", "pdfminer"):
            # Lower-fidelity, no-server fallback: raw PDF text → heuristic sections.
            text = _pdf_text(raw.content)
            if not text:
                raise NormaliseNeedsBackend(
                    "PDF text extraction yielded nothing (install pypdf, or use GROBID); §7."
                )
            return SectionedDoc(
                doi=raw.doi, format=DocFormat.PDF, title=None,
                sections=_split_text_into_sections(text),
                backend_used="text",
            )
        raise NormaliseNeedsBackend(
            f"PDF backend {self.backend!r} is not wired (use 'grobid', 'auto', or 'text'); §7."
        )


class HTMLNormaliser:
    """HTML → :class:`SectionedDoc`, deferred to a Minerva backend (§7, §18).

    Same shape as :class:`PDFNormaliser`: raises :class:`NormaliseNeedsBackend`
    without a configured backend.
    """

    def __init__(self, backend: str | None = None) -> None:
        self.backend = backend

    def normalise(self, raw: RawDocument) -> SectionedDoc:
        if not self.backend:
            raise NormaliseNeedsBackend(
                "HTML normalisation requires a backend "
                "(set Config.html_backend='text' for a basic lxml text scrape, or a "
                "Minerva backend); HTML-only DOIs fail explicitly without one (§7, §18)."
            )
        if self.backend.lower() in ("text", "lxml"):
            text = _html_text(raw.content)
            if not text:
                raise NormaliseNeedsBackend("HTML text extraction yielded nothing; §7.")
            return SectionedDoc(
                doi=raw.doi, format=DocFormat.HTML, title=None,
                sections=_split_text_into_sections(text),
                backend_used="html_text",
            )
        raise NormaliseNeedsBackend(
            f"HTML backend {self.backend!r} is not wired (use 'text'); §7."
        )


# --------------------------------------------------------------------------- #
# Dispatch (§7)
# --------------------------------------------------------------------------- #


def normalise(
    raw: RawDocument,
    pdf_backend: str | None = None,
    html_backend: str | None = None,
    grobid_url: str | None = None,
) -> SectionedDoc:
    """Dispatch a :class:`RawDocument` to the right normaliser by format (§7).

    JATS / publisher XML → :class:`JATSNormaliser`; PDF → :class:`PDFNormaliser`
    (GROBID backend at ``grobid_url``); HTML → :class:`HTMLNormaliser` (needs a
    backend, else raises :class:`NormaliseNeedsBackend`).
    """
    fmt = raw.doc_format
    if fmt in (DocFormat.JATS_XML, DocFormat.PUBLISHER_XML):
        return JATSNormaliser().normalise(raw)
    if fmt == DocFormat.PDF:
        return PDFNormaliser(backend=pdf_backend, grobid_url=grobid_url).normalise(raw)
    if fmt == DocFormat.HTML:
        return HTMLNormaliser(backend=html_backend).normalise(raw)
    # Unknown format: try JATS as a best-effort (publisher XML variants).
    return JATSNormaliser().normalise(raw)
