"""Offline test suite — normalise / extract / dedup / ledger / corpus / pipeline.

Network-free by construction (§2): nothing here makes a live request. The
pipeline end-to-end test seeds the §6 fetch cache with the golden JATS fixture
and runs with ``validate=False`` / ``do_datarefs=False``, so the whole deposited
chain (fetch-cache → normalise → extract → corpus → export) is exercised with no
network — and the §11 "recompute from cache" property is checked for idempotency.

Acceptance gate for Milestone 1 (§16): this suite green.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIXTURE = ROOT / "tests" / "fixtures" / "sample_jats.xml"

from litextract.config import Config  # noqa: E402
from litextract.models import (  # noqa: E402
    AccessionHit,
    AccessionType,
    DataClass,
    DataReference,
    DocFormat,
    RawDocument,
    RefType,
    Role,
    ResolvedSource,
    Section,
    SectionedDoc,
    StructureEntity,
    Status,
)


def _tmp_cfg(**kw) -> Config:
    d = Path(tempfile.mkdtemp())
    kw.setdefault("min_interval_s", 0.0)
    return Config(email="t@exeter.ac.uk", output_dir=d / "out", corpus_dir=d / "corpus", **kw)


def _raw_fixture(doi: str = "10.1101/2024.01.02.552285") -> RawDocument:
    return RawDocument(
        doi=doi,
        content=FIXTURE.read_bytes(),
        doc_format=DocFormat.JATS_XML,
        source_url="file://fixture",
    )


# --------------------------------------------------------------------------- #
# normalise (§7)
# --------------------------------------------------------------------------- #


class TestNormalise(unittest.TestCase):
    def setUp(self):
        from litextract import normalise

        self.normalise = normalise
        self.doc = normalise.JATSNormaliser().normalise(_raw_fixture())

    def test_title_and_sections(self):
        self.assertIn("designed filament binder", (self.doc.title or "").lower())
        names = {s.name for s in self.doc.sections}
        self.assertTrue({"abstract", "results", "methods", "data_availability"} <= names)

    def test_table_cells_not_fused(self):
        """PRESERVED FIX (§7/§14): adjacent cells must separate, not fuse."""
        table_text = self.doc.section_text("table")
        self.assertIn("filament 8ABC", table_text)
        self.assertNotIn("filament8ABC", table_text)
        self.assertIn("8DEF", table_text)

    def test_supplementary_links(self):
        hrefs = {s.href for s in self.doc.supplementary}
        self.assertEqual(len(self.doc.supplementary), 2)
        self.assertEqual(hrefs, {"media-1.fasta", "media-2.xlsx"})

    def test_data_availability_text(self):
        das = self.doc.section_text("data_availability")
        self.assertIn("zenodo.7654321", das)
        self.assertIn("github.com/example-lab", das)

    def test_material_and_methods_singular(self):
        """The 'Material and methods' (singular) heading maps to methods (§7 fix)."""
        xml = (
            b'<article><body><sec><title>Material and methods</title>'
            b"<p>Deposited under accession 7ABC.</p></sec></body></article>"
        )
        doc = self.normalise.JATSNormaliser().normalise(
            RawDocument(doi="10.1/x", content=xml, doc_format=DocFormat.JATS_XML, source_url="")
        )
        self.assertTrue(doc.has_section("methods"))

    def test_pdf_html_need_backend(self):
        with self.assertRaises(self.normalise.NormaliseNeedsBackend):
            self.normalise.normalise(
                RawDocument(doi="10.1/x", content=b"%PDF-1.4", doc_format=DocFormat.PDF, source_url="")
            )

    def test_malformed_is_empty_not_crash(self):
        doc = self.normalise.JATSNormaliser().normalise(
            RawDocument(doi="10.1/x", content=b"not xml at all", doc_format=DocFormat.JATS_XML, source_url="")
        )
        self.assertEqual(doc.sections, [])


# --------------------------------------------------------------------------- #
# extract (§8, §14)
# --------------------------------------------------------------------------- #


class TestExtract(unittest.TestCase):
    def setUp(self):
        from litextract import extract

        self.extract = extract

    def _doc(self) -> SectionedDoc:
        from litextract import normalise

        return normalise.JATSNormaliser().normalise(_raw_fixture())

    def test_cue_gating_strong_and_weak(self):
        strong, weak = self.extract.extract_accessions(self._doc())
        s = {h.accession for h in strong}
        w = {h.accession for h in weak}
        # Real accessions, strong:
        self.assertTrue({"7XYZ", "8ABC", "8DEF", "P0DTC2", "P12345"} <= s)
        self.assertIn("EMD-12345", s)
        # PRESERVED FIX (§14): a bare year / bare number never strong.
        self.assertNotIn("2021", s)
        self.assertNotIn("6789", s)
        self.assertIn("2021", w)
        self.assertIn("6789", w)

    def test_deposit_stem_is_a_cue(self):
        """PRESERVED FIX (§14): 'deposited as 8ABC' is strong via the deposit stem."""
        strong, _ = self.extract.find_in_text("Coordinates were deposited as 8ABC.", "methods")
        hit = next(h for h in strong if h.accession == "8ABC")
        self.assertEqual(hit.role, Role.DEPOSITED_CANDIDATE)

    def test_bare_accession_does_not_strengthen_non_pdb(self):
        """The bare word 'accession' is a PDB-only cue (§8); GenBank-shaped stays weak."""
        strong, weak = self.extract.find_in_text("See AB123456 and an accession nearby.", "results")
        self.assertFalse(any(h.accession == "AB123456" for h in strong))

    def test_build_entities_depositor_collapse(self):
        strong, _ = self.extract.extract_accessions(self._doc())
        entities = self.extract.build_structure_entities(strong, "10.1101/x", "Title")
        by_acc = {e.accession: e for e in entities}
        # 7XYZ appears in methods + data_availability → one entity, sections unioned.
        self.assertIn("7XYZ", by_acc)
        self.assertGreaterEqual(len(by_acc["7XYZ"].sections), 2)
        self.assertEqual(by_acc["7XYZ"].role, Role.DEPOSITED_CANDIDATE)

    def test_confidence_in_unit_range(self):
        e = StructureEntity(
            accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/x", paper_title="t",
            role=Role.DEPOSITED_CANDIDATE, sections=["methods"], contexts=["deposited 7XYZ"],
        )
        c = self.extract.score_confidence(e)
        self.assertTrue(0.0 <= c <= 1.0)
        self.assertEqual(e.confidence, c)


# --------------------------------------------------------------------------- #
# dedup (§10)
# --------------------------------------------------------------------------- #


class TestDedup(unittest.TestCase):
    def setUp(self):
        from litextract import dedup

        self.dedup = dedup

    def test_version_collapse(self):
        kept, dropped = self.dedup.dedup_exact(
            ["10.1101/2024.01.02.552285v1", "10.1101/2024.01.02.552285v2", "10.1234/abc"]
        )
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(dropped), 1)

    def test_preprint_published_link(self):
        papers = [
            {"doi": "10.1101/2024.01.02.552285", "title": "A designed filament binder", "authors": "Curie, M; Franklin, R"},
            {"doi": "10.1038/s41586-024-00001", "title": "A designed filament binder", "authors": "Marie Curie and Rosalind Franklin"},
        ]
        pairs = self.dedup.link_preprint_published(papers)
        self.assertEqual(pairs, [("10.1101/2024.01.02.552285", "10.1038/s41586-024-00001")])

    def test_crossref_link_authoritative(self):
        rs = ResolvedSource(doi="10.1101/2024.01.02.552285", is_preprint_of="10.1038/s41586-024-00001")
        pairs = self.dedup.link_via_crossref([rs])
        self.assertIn(("10.1101/2024.01.02.552285", "10.1038/s41586-024-00001"), pairs)


# --------------------------------------------------------------------------- #
# ledger (§11)
# --------------------------------------------------------------------------- #


class TestLedger(unittest.TestCase):
    def setUp(self):
        from litextract import corpus, ledger

        self.ledger = ledger
        self.conn = corpus.connect(_tmp_cfg())

    def tearDown(self):
        self.conn.close()

    def test_status_lifecycle_and_resumability(self):
        doi = "10.1/x"
        self.ledger.upsert_paper(self.conn, doi, title="t")
        self.assertEqual(self.ledger.get_status(self.conn, doi), Status.PENDING)
        self.assertTrue(self.ledger.should_process(self.conn, doi))
        self.ledger.set_status(self.conn, doi, Status.DONE)
        self.assertFalse(self.ledger.should_process(self.conn, doi))

    def test_failed_is_retryable(self):
        from litextract.models import ErrorClass

        doi = "10.1/y"
        self.ledger.record_error(self.conn, doi, ErrorClass.NO_OA_COPY, "no copy")
        self.assertEqual(self.ledger.get_status(self.conn, doi), Status.FAILED)
        self.assertTrue(self.ledger.should_process(self.conn, doi))

    def test_record_error_preserves_prior_note(self):
        """A later error with no note must not erase a prior diagnostic note (fix)."""
        from litextract.models import ErrorClass

        doi = "10.1/z"
        self.ledger.record_error(self.conn, doi, ErrorClass.FETCH_HTTP_ERROR, "boom")
        self.ledger.record_error(self.conn, doi, ErrorClass.FETCH_HTTP_ERROR, None)
        note = self.conn.execute("SELECT notes FROM papers WHERE doi=?", (doi,)).fetchone()[0]
        self.assertEqual(note, "boom")

    def test_run_report(self):
        doi = "10.1/r"
        self.ledger.set_status(self.conn, doi, Status.DONE)
        report = self.ledger.run_report(self.conn)
        self.assertEqual(report["totals"]["done"], 1)
        self.assertIn("counts_by_status", report)


# --------------------------------------------------------------------------- #
# corpus (§3, §9, §11)
# --------------------------------------------------------------------------- #


class TestCorpus(unittest.TestCase):
    def setUp(self):
        from litextract import corpus

        self.corpus = corpus
        self.conn = corpus.connect(_tmp_cfg())

    def tearDown(self):
        self.conn.close()

    def test_depositor_only_merge_unions_cited_by(self):
        a = StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/x",
                            paper_title="t", role=Role.DEPOSITED_CANDIDATE, sections=["methods"],
                            cited_by=["10.2/a"])
        b = StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/x",
                            paper_title="t", role=Role.DEPOSITED, sections=["data_availability"],
                            cited_by=["10.3/b"])
        self.corpus.upsert_structures(self.conn, [a])
        self.corpus.upsert_structures(self.conn, [b])
        rows = self.corpus.load_structures(self.conn)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0].cited_by), {"10.2/a", "10.3/b"})
        self.assertEqual(rows[0].role, Role.DEPOSITED)  # stronger role wins

    def test_data_reference_null_key_dedup(self):
        """NULL accession_or_doi (GitHub/supplement) must dedup, not duplicate (fix)."""
        def gh():
            return DataReference(paper_doi="10.1/x", paper_title="t", ref_type=RefType.GITHUB,
                                 data_class=DataClass.OTHER, accession_or_doi=None,
                                 source_url="https://github.com/lab/repo",
                                 origin_section="data_availability", retrieval="GitHub path")
        for _ in range(3):
            self.corpus.upsert_data_references(self.conn, [gh()])
        n = self.conn.execute("SELECT COUNT(*) FROM data_references").fetchone()[0]
        self.assertEqual(n, 1)

    def test_csv_exports(self):
        self.corpus.upsert_structures(self.conn, [
            StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/x", paper_title="t")
        ])
        cfg = _tmp_cfg()
        cfg.ensure_dirs()
        out = cfg.output_dir / "structures.csv"
        n = self.corpus.export_structures_csv(self.conn, out)
        self.assertEqual(n, 1)
        self.assertTrue(out.exists())


# --------------------------------------------------------------------------- #
# datarefs discover/parse/classify (§9) — offline only (no fetch network)
# --------------------------------------------------------------------------- #


class TestDatarefsOffline(unittest.TestCase):
    def setUp(self):
        from litextract.datarefs import classify, discover
        from litextract.datarefs.parse import parse_dataref

        self.discover = discover
        self.classify = classify
        self.parse_dataref = parse_dataref
        self.cfg = _tmp_cfg()

    def test_discover_candidates(self):
        from litextract import normalise

        doc = normalise.JATSNormaliser().normalise(_raw_fixture())
        hits = [AccessionHit(accession="EMD-12345", type=AccessionType.EMDB, section="methods", context="")]
        refs = self.discover(doc, hits, self.cfg)
        by_type = {}
        for r in refs:
            by_type.setdefault(r.ref_type, []).append(r)
        # Two supplements + a zenodo REPO_DOI + a GitHub repo + the EMDB accession.
        self.assertIn(RefType.GITHUB, by_type)
        self.assertIn(RefType.EMDB, by_type)
        self.assertTrue(any(r.accession_or_doi and "zenodo.7654321" in r.accession_or_doi
                            for r in by_type.get(RefType.REPO_DOI, [])))
        # EMDB landing URL must not be double-prefixed (fix).
        emdb = by_type[RefType.EMDB][0]
        self.assertNotIn("EMD-EMD-", emdb.source_url)

    def test_parse_fasta_offline(self):
        d = Path(tempfile.mkdtemp())
        fa = d / "designs.fasta"
        fa.write_text(">design1\nMKTAYIAKQR\n")
        ref = DataReference(paper_doi="10.1/x", paper_title="t", ref_type=RefType.REPO_DOI,
                            data_class=DataClass.OTHER, accession_or_doi=None, source_url="local",
                            origin_section="supplementary", retrieval="supplement link",
                            file_path=str(fa))
        ref = self.parse_dataref(ref, self.cfg)
        self.assertIn("MKTAYIAKQR", ref.parsed_payload)
        ref = self.classify(ref)
        self.assertEqual(ref.data_class, DataClass.FASTA_SEQUENCE)

    def test_class_from_cache_bin_extension(self):
        """A §6-cached '<sha>.fasta.bin' must classify as FASTA, not OTHER (fix)."""
        d = Path(tempfile.mkdtemp())
        f = d / "abc123.fasta.bin"
        f.write_text(">x\nMKT\n")
        ref = DataReference(paper_doi="10.1/x", paper_title="t", ref_type=RefType.REPO_DOI,
                            data_class=DataClass.OTHER, accession_or_doi=None, source_url="u",
                            origin_section="supplementary", retrieval="supplement link",
                            file_path=str(f))
        self.parse_dataref(ref, self.cfg)
        ref = self.classify(ref)
        self.assertEqual(ref.data_class, DataClass.FASTA_SEQUENCE)


# --------------------------------------------------------------------------- #
# pipeline end-to-end — fully offline via a seeded fetch cache (§11, §16)
# --------------------------------------------------------------------------- #


class TestPipelineOffline(unittest.TestCase):
    def setUp(self):
        from litextract import corpus
        from litextract.fetch import cache_key, write_cache

        self.cfg = _tmp_cfg()
        self.conn = corpus.connect(self.cfg)
        self.doi = "10.1101/2024.01.02.552285"
        # Seed the §6 fetch cache with the golden JATS so resolve+fetch are skipped.
        write_cache(
            self.cfg.corpus_dir,
            cache_key(self.doi),
            FIXTURE.read_bytes(),
            {"doi": self.doi, "doc_format": DocFormat.JATS_XML.value,
             "source_url": "file://fixture", "route_kind": None, "mimetype": "application/xml"},
        )

    def tearDown(self):
        self.conn.close()

    def test_end_to_end_from_cache(self):
        from litextract import corpus, pipeline

        res = pipeline.process_doi(
            self.conn, self.cfg, self.doi,
            {"title": "Cryo-EM structure"}, validate=False, do_datarefs=False,
        )
        self.assertEqual(res.status, Status.DONE)
        self.assertTrue(res.from_cache)
        accs = {e.accession for e in corpus.load_structures(self.conn)}
        self.assertTrue({"7XYZ", "8ABC", "8DEF", "P0DTC2", "P12345"} <= accs)
        self.assertNotIn("2021", accs)

    def test_recompute_from_cache_is_idempotent(self):
        """§11: reprocessing from cache must not duplicate rows (depositor-only merge)."""
        from litextract import corpus, ledger, pipeline

        pipeline.process_doi(self.conn, self.cfg, self.doi, {}, validate=False, do_datarefs=False)
        n1 = len(corpus.load_structures(self.conn))
        # Force a recompute (as an extractor fix would) and re-run from cache.
        ledger.set_status(self.conn, self.doi, Status.PENDING)
        res = pipeline.process_doi(self.conn, self.cfg, self.doi, {}, validate=False, do_datarefs=False)
        n2 = len(corpus.load_structures(self.conn))
        self.assertTrue(res.from_cache)
        self.assertEqual(n1, n2)


class TestGROBIDBackend(unittest.TestCase):
    """GROBID PDF backend (§7): TEI → SectionedDoc, network-free via the fixture."""

    def setUp(self):
        from litextract import normalise

        self.normalise = normalise
        self.tei = (ROOT / "tests" / "fixtures" / "sample_tei.xml").read_bytes()

    def test_parse_tei_sections_and_table_fix(self):
        doc = self.normalise._parse_tei(self.tei, "10.1/x")
        names = {s.name for s in doc.sections}
        self.assertIn("designed filament binder", (doc.title or ""))
        self.assertTrue({"abstract", "methods", "results", "table"} <= names)
        # §14 preserved fix carries into TEI: table cells stay separated.
        self.assertIn("filament 8ABC", doc.section_text("table"))
        self.assertNotIn("filament8ABC", doc.section_text("table"))

    def test_extraction_from_tei(self):
        from litextract import extract

        doc = self.normalise._parse_tei(self.tei, "10.1/x")
        strong, _ = extract.extract_accessions(doc)
        accs = {h.accession for h in strong}
        self.assertTrue({"7XYZ", "P12345", "P0DTC2", "EMD-12345", "8ABC"} <= accs)

    def test_no_backend_raises(self):
        with self.assertRaises(self.normalise.NormaliseNeedsBackend):
            self.normalise.PDFNormaliser(backend=None).normalise(
                RawDocument(doi="10.1/x", content=b"%PDF", doc_format=DocFormat.PDF, source_url="")
            )

    def test_grobid_unreachable_raises(self):
        N = self.normalise
        orig = N._grobid_process
        N._grobid_process = lambda pdf, url, t: None  # simulate an unreachable server
        try:
            with self.assertRaises(N.NormaliseNeedsBackend):
                N.PDFNormaliser(backend="grobid").normalise(
                    RawDocument(doi="10.1/x", content=b"%PDF", doc_format=DocFormat.PDF, source_url="")
                )
        finally:
            N._grobid_process = orig


class TestTextFallback(unittest.TestCase):
    """No-server PDF/HTML text fallback (§7): full-text scan instead of abstract-only."""

    def setUp(self):
        from litextract import normalise

        self.normalise = normalise

    def test_html_text_mode_strips_scripts_and_extracts(self):
        from litextract import extract

        html = (
            b"<html><head><style>.x{color:red}</style></head><body>"
            b"<h2>Methods</h2><p>Coordinates were deposited in the PDB under accession code 7XYZ.</p>"
            b"<script>evil()</script></body></html>"
        )
        doc = self.normalise.HTMLNormaliser(backend="text").normalise(
            RawDocument(doi="10.1/x", content=html, doc_format=DocFormat.HTML, source_url="")
        )
        full = doc.full_text()
        self.assertIn("7XYZ", full)
        self.assertNotIn("evil()", full)  # <script> dropped
        strong, _ = extract.extract_accessions(doc)
        self.assertIn("7XYZ", {h.accession for h in strong})

    def test_section_splitter_maps_headings(self):
        text = (
            "Some Title\nIntroduction\nbackground prose\n"
            "Materials and methods\nCoordinates deposited under accession 7XYZ.\n"
            "References\n1. Foo et al."
        )
        secs = self.normalise._split_text_into_sections(text)
        self.assertTrue({"introduction", "methods"} <= {s.name for s in secs})

    def test_html_no_backend_still_raises(self):
        with self.assertRaises(self.normalise.NormaliseNeedsBackend):
            self.normalise.HTMLNormaliser(backend=None).normalise(
                RawDocument(doi="10.1/x", content=b"<html></html>", doc_format=DocFormat.HTML, source_url="")
            )


class TestLLMClassifier(unittest.TestCase):
    """Deposited-vs-cited LLM classifier (§8, §19) — network-free via degrade + a fake client."""

    def _entities(self):
        return [
            StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/x",
                            paper_title="T", role=Role.DEPOSITED_CANDIDATE,
                            sections=["methods"], contexts=["deposited 7XYZ"], confidence=0.7),
            StructureEntity(accession="2CCA", type=AccessionType.PDB, paper_doi="10.1/x",
                            paper_title="T", role=Role.UNKNOWN,
                            sections=["discussion"], contexts=["compared to 2CCA"], confidence=0.4),
        ]

    def test_degrades_without_key(self):
        from litextract import classify
        from litextract.config import Config

        cfg = Config(email="t@e.x")  # no anthropic_api_key
        cfg.anthropic_api_key = None
        ents = self._entities()
        out = classify.classify_roles(ents, cfg)  # must NOT raise / must no-op
        self.assertEqual(out[0].role, Role.DEPOSITED_CANDIDATE)  # regex role unchanged
        self.assertEqual(out[1].role, Role.UNKNOWN)

    def test_refines_roles_with_fake_client(self):
        from litextract import classify
        from litextract.config import Config

        cfg = Config(email="t@e.x")
        cfg.anthropic_api_key = "sk-test"

        class _ToolUse:
            type = "tool_use"
            name = "classify_accessions"
            input = {"classifications": [
                {"accession": "7XYZ", "role": "deposited", "confidence": 0.95},
                {"accession": "2CCA", "role": "cited", "confidence": 0.9},
            ]}

        class _Resp:
            content = [_ToolUse()]

        class _Messages:
            def create(self, **kw):
                # sanity: forced tool use + correct model
                assert kw["tool_choice"]["name"] == "classify_accessions"
                assert kw["model"] == "claude-opus-4-8"
                return _Resp()

        class _FakeClient:
            messages = _Messages()

        ents = self._entities()
        classify.classify_roles(ents, cfg, client=_FakeClient())
        self.assertEqual(ents[0].role, Role.DEPOSITED)   # candidate → deposited
        self.assertEqual(ents[1].role, Role.CITED)       # unknown → cited
        self.assertGreater(ents[0].confidence, 0.7)      # regex↔LLM agreement nudged up

    def test_api_error_keeps_regex_role(self):
        from litextract import classify
        from litextract.config import Config

        cfg = Config(email="t@e.x")
        cfg.anthropic_api_key = "sk-test"

        class _Boom:
            class messages:
                @staticmethod
                def create(**kw):
                    raise RuntimeError("api down")

        ents = self._entities()
        classify.classify_roles(ents, cfg, client=_Boom())  # must swallow + no-op
        self.assertEqual(ents[0].role, Role.DEPOSITED_CANDIDATE)


class _FakeResp:
    """Minimal stand-in for a requests.Response (offline validator tests)."""

    def __init__(self, status_code: int, json_data=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._json = json_data if json_data is not None else {}

    def json(self):
        return self._json


class TestENAGenBankValidators(unittest.TestCase):
    """ENA + GenBank existence validators (§8 step 1) — endpoint-specific hit/miss."""

    def setUp(self):
        from litextract import extract

        self.extract = extract

    def test_ena_hit_miss_unknown(self):
        from unittest.mock import patch

        # 200 with a non-empty summaries array → exists.
        with patch("requests.get", return_value=_FakeResp(200, {"summaries": [{"a": 1}]})):
            self.assertIs(self.extract.validate_ena("PRJNA819071"), True)
        # 200 with empty summaries → not a real record.
        with patch("requests.get", return_value=_FakeResp(200, {"summaries": []})):
            self.assertIs(self.extract.validate_ena("PRJNA000000"), False)
        # 400 (well-formed but unknown / malformed) → confident miss.
        with patch("requests.get", return_value=_FakeResp(400)):
            self.assertIs(self.extract.validate_ena("ERR9999999999"), False)
        # 500 is ambiguous (server error vs miss) → unknown, never penalise.
        with patch("requests.get", return_value=_FakeResp(500)):
            self.assertIsNone(self.extract.validate_ena("SAMN26898552"))
        # network error → unknown, never crash.
        with patch("requests.get", side_effect=RuntimeError("down")):
            self.assertIsNone(self.extract.validate_ena("SRX156386"))

    def test_genbank_parses_body_not_status(self):
        from unittest.mock import patch

        # NCBI esummary ALWAYS returns 200: a hit has non-empty result.uids.
        def hit(url, **kw):
            if "db=nuccore" in url:
                return _FakeResp(200, {"result": {"uids": ["123"], "123": {}}})
            return _FakeResp(200, {"result": {"uids": []}, "error": "Invalid uid"})

        with patch("requests.get", side_effect=hit):
            self.assertIs(self.extract.validate_genbank("OQ121838.1"), True)

        # 200 + empty uids from BOTH dbs → genuine miss (False), not unknown.
        with patch("requests.get", return_value=_FakeResp(200, {"result": {"uids": []}})):
            self.assertIs(self.extract.validate_genbank("ZZ999999"), False)

        # No clean 200 anywhere (e.g. 500) → unknown (saw_response gates False).
        with patch("requests.get", return_value=_FakeResp(500)):
            self.assertIsNone(self.extract.validate_genbank("OQ121838"))

    def test_dispatcher_routes_ena_and_genbank(self):
        from unittest.mock import patch

        with patch.object(self.extract, "validate_ena", return_value=True) as ve, \
             patch.object(self.extract, "validate_genbank", return_value=False) as vg:
            self.assertIs(
                self.extract.validate_accession("PRJNA819071", AccessionType.ENA), True
            )
            self.assertIs(
                self.extract.validate_accession("OQ121838.1", AccessionType.GENBANK), False
            )
            ve.assert_called_once()
            vg.assert_called_once()
        # AlphaFold still has no backend → unknown.
        self.assertIsNone(
            self.extract.validate_accession("AF-P12345-F1", AccessionType.ALPHAFOLD)
        )


class TestOrganismProtein(unittest.TestCase):
    """Organism/protein linking (§2 step 2): key-free heuristic + LLM pass-through."""

    def setUp(self):
        from litextract import extract

        self.extract = extract

    def test_detect_organism_alias_and_binomial(self):
        self.assertEqual(self.extract.detect_organism("expressed in E. coli BL21"),
                         "Escherichia coli")
        self.assertEqual(self.extract.detect_organism("the Acinetobacter baumannii pilus"),
                         "Acinetobacter baumannii")
        # A capitalised-lowercase pair whose genus is NOT known stays unmatched.
        self.assertIsNone(self.extract.detect_organism("Figure shows the result"))

    def test_detect_protein_phrase_trimmed_at_clause_boundary(self):
        self.assertEqual(
            self.extract.detect_protein("the cryo-EM structure of monomeric OutG is deposited"),
            "monomeric OutG",
        )
        self.assertIsNone(self.extract.detect_protein("no relevant phrase here"))

    def test_enrich_fills_blank_only_no_network(self):
        e = StructureEntity(
            accession="8ABC", type=AccessionType.PDB, paper_doi="10.1/x", paper_title="t",
            contexts=["structure of the type IV pilus from Pseudomonas aeruginosa was solved"],
        )
        self.extract.enrich_organism_protein([e])
        self.assertEqual(e.organism, "Pseudomonas aeruginosa")
        self.assertTrue(e.protein and "pilus" in e.protein)
        # Fill-blank: a pre-set value is never clobbered.
        e2 = StructureEntity(
            accession="9DEF", type=AccessionType.PDB, paper_doi="10.1/x", paper_title="t",
            organism="Homo sapiens", contexts=["from E. coli"],
        )
        self.extract.enrich_organism_protein([e2])
        self.assertEqual(e2.organism, "Homo sapiens")

    def test_build_structure_entities_populates_organism(self):
        hits, _ = self.extract.find_in_text(
            "Coordinates were deposited in the PDB under accession code 7XYZ for the "
            "pilin protein from Neisseria gonorrhoeae.",
            section="methods",
        )
        ents = self.extract.build_structure_entities(hits, "10.1/x", "t")
        ent = next(e for e in ents if e.accession == "7XYZ")
        self.assertEqual(ent.organism, "Neisseria gonorrhoeae")

    def test_llm_passes_through_organism_protein_even_when_role_unknown(self):
        from litextract import classify
        from litextract.config import Config

        cfg = Config(email="t@e.x")
        cfg.anthropic_api_key = "sk-test"

        class _ToolUse:
            type = "tool_use"
            name = "classify_accessions"
            input = {"classifications": [
                {"accession": "7XYZ", "role": "unknown", "confidence": 0.5,
                 "organism": "Escherichia coli", "protein": "FimH adhesin"},
            ]}

        class _Resp:
            content = [_ToolUse()]

        class _FakeClient:
            class messages:
                @staticmethod
                def create(**kw):
                    return _Resp()

        ents = [StructureEntity(accession="7XYZ", type=AccessionType.PDB,
                                paper_doi="10.1/x", paper_title="T", role=Role.UNKNOWN,
                                contexts=["x"], confidence=0.5)]
        classify.classify_roles(ents, cfg, client=_FakeClient())
        # Role stayed unknown, but organism/protein were captured (assigned BEFORE
        # the unknown-role short-circuit).
        self.assertEqual(ents[0].role, Role.UNKNOWN)
        self.assertEqual(ents[0].organism, "Escherichia coli")
        self.assertEqual(ents[0].protein, "FimH adhesin")


class TestGROBIDAutoBackend(unittest.TestCase):
    """GROBID 'auto' backend (§7 step 3): GROBID when up, graceful text fallback."""

    def setUp(self):
        from litextract import normalise

        self.normalise = normalise
        self.tei = (ROOT / "tests" / "fixtures" / "sample_tei.xml").read_bytes()
        self._raw = RawDocument(doi="10.1/x", content=b"%PDF-1.7 ...",
                                doc_format=DocFormat.PDF, source_url="")

    def test_auto_uses_grobid_when_reachable(self):
        N = self.normalise
        orig = N._grobid_process
        N._grobid_process = lambda pdf, url, t: self.tei  # server "up"
        try:
            doc = N.PDFNormaliser(backend="auto").normalise(self._raw)
            self.assertEqual(doc.backend_used, "grobid")
            self.assertTrue(doc.sections)
        finally:
            N._grobid_process = orig

    def test_auto_falls_back_to_text_when_grobid_down(self):
        N = self.normalise
        og, ot = N._grobid_process, N._pdf_text
        N._grobid_process = lambda pdf, url, t: None  # server down
        N._pdf_text = lambda b: "Methods\nCoordinates deposited under accession 7XYZ.\n"
        try:
            doc = N.PDFNormaliser(backend="auto").normalise(self._raw)
            self.assertEqual(doc.backend_used, "text")  # fell back, did NOT raise
            from litextract import extract
            strong, _ = extract.extract_accessions(doc)
            self.assertIn("7XYZ", {h.accession for h in strong})
        finally:
            N._grobid_process, N._pdf_text = og, ot

    def test_strict_grobid_still_raises_when_down(self):
        N = self.normalise
        orig = N._grobid_process
        N._grobid_process = lambda pdf, url, t: None
        try:
            with self.assertRaises(N.NormaliseNeedsBackend):
                N.PDFNormaliser(backend="grobid").normalise(self._raw)
        finally:
            N._grobid_process = orig

    def test_jats_backend_used_stamped(self):
        doc = self.normalise.JATSNormaliser().normalise(_raw_fixture())
        self.assertEqual(doc.backend_used, "jats")


class TestNonRedundantSets(unittest.TestCase):
    """Cross-DOI non-redundant accession sets + corpus_summary (§5 step 5, §13)."""

    def setUp(self):
        from litextract import corpus

        self.corpus = corpus
        self.conn = corpus.connect(_tmp_cfg())

    def tearDown(self):
        self.conn.close()

    def test_shared_accession_collapses_across_dois(self):
        # Same accession 7XYZ deposited in paper A, cited in paper B.
        a = StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/a",
                            paper_title="A", role=Role.DEPOSITED_CANDIDATE,
                            canonical_sequence="MKV")
        b = StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/b",
                            paper_title="B", role=Role.CITED)
        c = StructureEntity(accession="2CCA", type=AccessionType.PDB, paper_doi="10.1/a",
                            paper_title="A", role=Role.DEPOSITED_CANDIDATE,
                            canonical_sequence="MKV")  # identical seq → sequence_group
        self.corpus.upsert_structures(self.conn, [a, b, c])

        nr = self.corpus.nonredundant_accession_sets(self.conn)
        by_acc = {g["accession"]: g for g in nr}
        self.assertEqual(len(nr), 2)  # 7XYZ + 2CCA, not 3 rows
        g = by_acc["7XYZ"]
        self.assertEqual(g["n_papers"], 2)
        self.assertEqual(set(g["papers"]), {"10.1/a", "10.1/b"})
        self.assertIn("10.1/a", g["depositors"])
        self.assertIn("10.1/b", g["citers"])
        # 7XYZ and 2CCA share the identical canonical sequence → grouped.
        self.assertEqual(by_acc["7XYZ"]["sequence_group"], by_acc["2CCA"]["sequence_group"])
        self.assertIsNotNone(by_acc["7XYZ"]["sequence_group"])

    def test_corpus_summary_counts(self):
        ents = [
            StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/a",
                            paper_title="A", role=Role.DEPOSITED_CANDIDATE, validated=True,
                            organism="Escherichia coli"),
            StructureEntity(accession="PRJNA1", type=AccessionType.ENA, paper_doi="10.1/a",
                            paper_title="A", role=Role.DEPOSITED_CANDIDATE, validated=False),
            StructureEntity(accession="EMD-1", type=AccessionType.EMDB, paper_doi="10.1/b",
                            paper_title="B", role=Role.UNKNOWN),  # validated None
        ]
        self.corpus.upsert_structures(self.conn, ents)
        s = self.corpus.corpus_summary(self.conn)
        self.assertEqual(s["structures_total"], 3)
        self.assertEqual(s["validated_total"], 1)
        self.assertEqual(s["invalid_total"], 1)
        self.assertEqual(s["unvalidated_total"], 1)
        self.assertEqual(s["organism_populated"], 1)
        self.assertEqual(s["papers_with_structures"], 2)
        self.assertEqual(s["nr_accession_sets"], 3)
        self.assertEqual(s["by_type"]["pdb"]["validated"], 1)
        self.assertEqual(s["by_type"]["ena"]["invalid"], 1)


class _FakeHTTP:
    """Stand-in for a requests / curl_cffi Response (offline fetch-transport tests)."""

    def __init__(self, status_code: int, content: bytes = b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}

    def json(self):
        import json as _json
        return _json.loads(self.content)


class TestCloudflareFetcher(unittest.TestCase):
    """curl_cffi transport + 403/404 classification + per-route note surfacing (§6)."""

    def setUp(self):
        from litextract import fetch

        self.fetch = fetch

    def test_classify_4xx_distinguishes_cloudflare_from_404(self):
        F = self.fetch.BaseFetcher
        cf = _FakeHTTP(403, b"<html><head><title>Just a moment...</title></head></html>",
                       {"server": "cloudflare", "cf-mitigated": "challenge"})
        self.assertEqual(F._classify_4xx(403, cf), "HTTP 403 (cloudflare challenge)")
        self.assertEqual(F._classify_4xx(404, _FakeHTTP(404)), "HTTP 404 (not found)")
        self.assertEqual(F._classify_4xx(403, _FakeHTTP(403, b"nope", {})),
                         "HTTP 403 (forbidden)")

    def test_get_records_reason_and_returns_none_on_403(self):
        from unittest.mock import patch

        f = self.fetch.BiorxivFetcher()
        cfg = _tmp_cfg(max_retries=1)
        cf = _FakeHTTP(403, b"just a moment", {"server": "cloudflare"})
        with patch.object(self.fetch.BaseFetcher, "_transport_get", lambda *a, **k: cf):
            self.assertIsNone(f._get("https://x/y", cfg, accept="application/pdf"))
        self.assertIn("cloudflare", f.last_note)

    def test_get_returns_response_on_200(self):
        from unittest.mock import patch

        f = self.fetch.BiorxivFetcher()
        cfg = _tmp_cfg()
        ok = _FakeHTTP(200, b"%PDF-1.6 ...", {"Content-Type": "application/pdf"})
        with patch.object(self.fetch.BaseFetcher, "_transport_get", lambda *a, **k: ok):
            resp = f._get("https://x/y.pdf", cfg, accept="application/pdf")
        self.assertIsNotNone(resp)
        self.assertEqual(resp.status_code, 200)

    def test_orchestrator_surfaces_cloudflare_note(self):
        from unittest.mock import patch
        from litextract.models import Route, RouteKind

        cfg = _tmp_cfg(max_retries=1)
        rs = ResolvedSource(
            doi="10.1101/x", is_biorxiv=True,
            routes=[Route(kind=RouteKind.BIORXIV_PDF,
                          url="https://www.biorxiv.org/content/10.1101/x.full.pdf",
                          priority=50, doc_format=DocFormat.PDF)],
        )
        cf = _FakeHTTP(403, b"just a moment", {"server": "cloudflare"})
        with patch.object(self.fetch.BaseFetcher, "_transport_get", lambda *a, **k: cf):
            orch = self.fetch.FetchOrchestrator(cfg)
            doc, notes = orch.fetch(rs)
        self.assertIsNone(doc)
        joined = " | ".join(notes)
        self.assertIn("biorxiv_pdf", joined)
        self.assertIn("cloudflare", joined)  # not the old opaque "no document"

    def test_curl_cffi_transport_is_available(self):
        # The bypass is only real if curl_cffi actually imported (it's a dep now).
        self.assertTrue(self.fetch._impersonation_active(),
                        "curl_cffi not active — Cloudflare bypass unavailable")


class TestPilinHarness(unittest.TestCase):
    """The Pilin test harness numbering + report assembly (§ harness, offline)."""

    def setUp(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import pilin_test  # noqa

        self.h = pilin_test
        from litextract import corpus
        self.corpus = corpus
        self.conn = corpus.connect(_tmp_cfg())

    def tearDown(self):
        self.conn.close()

    def test_next_test_n_increments(self):
        d = Path(tempfile.mkdtemp())
        self.assertEqual(self.h.next_test_n(d), 1)
        (d / "test_1.md").write_text("x")
        (d / "test_2.md").write_text("x")
        self.assertEqual(self.h.next_test_n(d), 3)

    def test_assemble_report_shape(self):
        self.corpus.upsert_structures(self.conn, [
            StructureEntity(accession="7XYZ", type=AccessionType.PDB, paper_doi="10.1/a",
                            paper_title="A", role=Role.DEPOSITED_CANDIDATE, validated=True),
        ])
        rep = self.h.assemble_report(self.conn, "global", ["10.1/a"])
        self.assertEqual(rep["structures"]["structures_total"], 1)
        self.assertIn("status", rep)
        self.assertIn("nr_sets", rep)
        # render must not raise on a minimal meta with no previous run.
        meta = {"name": "test_1", "prev_name": "test_0", "when": "now", "mode": "snapshot",
                "scope": "n/a", "validate": False, "live": False, "corpus": "x",
                "isolated": True, "collection": "global", "duration_s": 0.1, "artifacts": []}
        md = self.h.render_markdown(rep, meta, None)
        self.assertIn("# Pilin extraction test", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
