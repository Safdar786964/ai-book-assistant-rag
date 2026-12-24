"""Unit and integration tests for Urdu/multilingual PDF extraction, OCR, and retrieval."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pypdf import PdfWriter

from app import config
from app.services import embeddings as emb_module
from app.services.agentic_rag import check_answer_groundedness, run_agentic_rag
from app.services.ocr_service import load_ocr_cache, save_ocr_cache
from app.services.pdf_loader import load_single_pdf
from app.services.retriever import RetrievedPassage, analyze_query, retrieve_advanced_passages
from app.services.text_splitter import split_book_documents
from app.services.urdu_text import (
    assess_text_quality,
    detect_text_language,
    normalize_urdu_for_search,
    normalize_urdu_text,
)
from app.services.vector_store import get_chroma_vector_store, get_library_stats, sync_library
from app.utils.helpers import sha256_file


class _MultilingualFakeEmbeddings(Embeddings):
    """Deterministic keyword-sensitive 8D embeddings separating Urdu and English topics."""

    def _vec(self, text: str) -> list[float]:
        norm = normalize_urdu_for_search(text)
        ur_murshid = float(any(t in norm for t in ("مرشد", "کامل", "پہچان", "نور", "الہدی")))
        ur_faqr = float(any(t in norm for t in ("فقر", "فقیر", "باہو")))
        en_faqr = float(any(t in norm for t in ("faqr", "faqeer", "bahoo")))
        en_ocean = float(any(t in norm for t in ("ocean", "abyat", "poetry")))
        is_ur = 1.0 if detect_text_language(text) == "ur" else 0.0
        is_en = 1.0 if detect_text_language(text) == "en" else 0.0
        return [
            0.1 + 3.0 * ur_murshid,
            0.1 + 2.5 * ur_faqr,
            0.1 + 2.5 * en_faqr,
            0.1 + 2.5 * en_ocean,
            0.1 + 1.5 * is_ur,
            0.1 + 1.5 * is_en,
            0.2,
            0.2,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _write_blank_pdf(path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with path.open("wb") as f:
        writer.write(f)


def test_urdu_text_normalization_and_rtl_repair():
    # Visually reversed presentation forms: "لم" + "عا" -> "ملعا" -> reversed to logical "عالم"
    visually_reversed = "\ufee2\ufee0\ufecc\ufe8e"  # م(isolated/final order reversed)
    # Specifically Final Meem (\ufee2) + Medial Lam (\ufee0) + Initial Ain (\ufecc) + Final Alef (\ufe8e)
    # Reversed string -> \ufe8e\ufecc\ufee0\ufee2 -> NFKC -> اعلم ; wait let's test "مرشد"
    # Logical "مرشد": Meem-init (\ufee3), Re-final (\ufeae), Sheen-init (\ufeb7), Dal-final (\ufeaa)
    # Visual LTR: \ufeaa\ufeb7\ufeae\ufee3
    visual_murshid = "\ufeaa\ufeb7\ufeae\ufee3"
    assert normalize_urdu_text(visual_murshid) == "مرشد"

    # Search normalization harmonizes Arabic/Urdu variants and diacritics
    s1 = normalize_urdu_for_search("نور الہُدیٰ كى ياد")
    s2 = normalize_urdu_for_search("نور الہدی کی یاد")
    assert s1 == s2

    assert detect_text_language("نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟") == "ur"
    assert detect_text_language("What does Sultan Bahoo say about Faqr?") == "en"
    assert detect_text_language("Sultan Bahoo فرمودات on Faqr فقر") == "mixed"

    good_urdu = assess_text_quality("مرشدِ کامل ہر وقت طالبِ مولیٰ کی باطنی تربیت فرماتا ہے۔")
    assert good_urdu.is_valid is True
    assert good_urdu.quality_score >= 0.6

    empty_bad = assess_text_quality("چ ن ب")
    assert empty_bad.is_valid is False


def test_ocr_cache_recovers_scanned_pdf_and_preserves_metadata(tmp_path: Path):
    books_dir = tmp_path / "books"
    cache_dir = tmp_path / "ocr_cache"
    books_dir.mkdir()
    pdf_path = books_dir / "noor-ul-huda-u-s.pdf"
    _write_blank_pdf(pdf_path)

    file_hash = sha256_file(pdf_path)
    urdu_page = "نور الہدیٰ کے مطابق مرشدِ کامل طالب کو اسمِ اللہ ذات کی معرفت عطا فرماتا ہے۔"
    save_ocr_cache(file_hash, {1: urdu_page}, engine="ocr_easyocr", cache_dir=cache_dir)
    assert 1 in load_ocr_cache(file_hash, cache_dir=cache_dir)

    res = load_single_pdf(
        pdf_path,
        books_dir=books_dir,
        enable_ocr=True,
        ocr_cache_dir=cache_dir,
    )
    assert res.status == "success"
    assert res.extraction_method == "ocr_cache"
    assert res.book_language == "ur"
    assert res.ocr_pages == [1]
    assert res.avg_quality_score >= 0.35
    assert len(res.documents) == 1
    meta = res.documents[0].metadata
    assert meta["book_name"] == "Noor Ul Huda U S"
    assert meta["page_number"] == 1
    assert meta["book_language"] == "ur"
    assert meta["page_language"] == "ur"


def test_local_e5_embeddings_add_passage_and_query_prefixes(monkeypatch):
    recorded_inputs: list[list[str] | str] = []

    class _FakeVec:
        def __init__(self, vals):
            self._vals = vals

        def tolist(self):
            return list(self._vals)

    class _FakeST:
        def encode(self, inputs, **kwargs):
            recorded_inputs.append(inputs)
            if isinstance(inputs, list):
                return [_FakeVec([1.0, 0.0]) for _ in inputs]
            return _FakeVec([0.0, 1.0])

    monkeypatch.setattr(emb_module, "_load_sentence_transformer", lambda name: _FakeST())
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local")
    monkeypatch.setattr(config, "LOCAL_EMBED_MODEL", "intfloat/multilingual-e5-small")

    model = emb_module.get_embeddings_model()
    doc_vecs = model.embed_documents(["مرشد کامل"])
    query_vec = model.embed_query("مرشد کامل کیا ہے؟")

    assert len(doc_vecs) == 1
    assert len(query_vec) == 2
    assert recorded_inputs[0] == ["passage: مرشد کامل"]
    assert recorded_inputs[1] == "query: مرشد کامل کیا ہے؟"


def test_analyze_query_detects_language_and_requested_book():
    books_map = {
        "Noor Ul Huda U S": "ur",
        "Nu R Ul Huda The Light Of Guidance": "en",
        "Heart Deeper Than Ocean": "en",
    }

    ur_qa = analyze_query(
        "نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟",
        available_books=books_map,
    )
    assert ur_qa.language == "ur"
    assert ur_qa.requested_book == "Noor Ul Huda U S"

    en_qa = analyze_query(
        "What does Nu r ul Huda say about guidance?",
        available_books=books_map,
    )
    assert en_qa.language == "en"
    assert en_qa.requested_book == "Nu R Ul Huda The Light Of Guidance"


def test_language_aware_retrieval_avoids_english_dominance(tmp_path: Path, monkeypatch):
    chroma_dir = tmp_path / "chroma_db"
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local")
    monkeypatch.setattr(config, "LOCAL_EMBED_MODEL", "fake-multilingual")
    fake_emb = _MultilingualFakeEmbeddings()

    raw_docs = [
        Document(
            page_content=(
                "Heart Deeper Than Ocean discusses Sufi poetry, spiritual devotion, "
                "and guidance in English commentary."
            ),
            metadata={
                "book_name": "Heart Deeper Than Ocean",
                "file_name": "heart.pdf",
                "source": "books/heart.pdf",
                "page_number": 12,
                "book_language": "en",
                "page_language": "en",
                "extraction_method": "pymupdf",
                "quality_score": 0.95,
            },
        ),
        Document(
            page_content=(
                "نور الہدیٰ کے مطابق مرشدِ کامل وہ ہے جو طالب کو اسمِ اللہ ذات کی حاضرات اور معرفتِ الٰہی عطا کرے۔"
            ),
            metadata={
                "book_name": "Noor Ul Huda U S",
                "file_name": "noor-ul-huda-u-s.pdf",
                "source": "books/noor-ul-huda-u-s.pdf",
                "page_number": 45,
                "book_language": "ur",
                "page_language": "ur",
                "extraction_method": "ocr_easyocr",
                "quality_score": 0.88,
            },
        ),
    ]
    split_res = split_book_documents(raw_docs, chunk_size=500, chunk_overlap=50)
    store = get_chroma_vector_store(embeddings=fake_emb, chroma_db_dir=chroma_dir)
    ids = [d.metadata["chunk_id"] for d in split_res.chunks]
    store.add_documents(split_res.chunks, ids=ids)

    outcome = retrieve_advanced_passages(
        query="نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟",
        k=2,
        use_hybrid=True,
        use_reranker=False,
        use_query_rewrite=False,
        embeddings=fake_emb,
        chroma_db_dir=chroma_dir,
    )
    assert outcome.passages
    assert outcome.passages[0].book_name == "Noor Ul Huda U S"
    assert outcome.passages[0].page_number == 45
    assert outcome.passages[0].metadata.get("book_language") == "ur"


def test_agentic_rag_urdu_groundedness_and_routing(tmp_path: Path, monkeypatch):
    chroma_dir = tmp_path / "chroma_db"
    books_dir = tmp_path / "books"
    cache_dir = tmp_path / "ocr_cache"
    conv_db = tmp_path / "conv.db"
    books_dir.mkdir()

    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local")
    monkeypatch.setattr(config, "LOCAL_EMBED_MODEL", "fake-multilingual")
    monkeypatch.setattr(config, "OCR_CACHE_DIR", cache_dir)
    monkeypatch.setattr(config, "ENABLE_LOCAL_OCR", True)

    pdf_path = books_dir / "noor-ul-huda-u-s.pdf"
    _write_blank_pdf(pdf_path)
    save_ocr_cache(
        sha256_file(pdf_path),
        {1: "نور الہدیٰ میں فرمایا گیا ہے کہ مرشدِ کامل طالب کو تصورِ اسمِ اللہ ذات کی راہ دکھاتا ہے۔"},
        engine="ocr_easyocr",
        cache_dir=cache_dir,
    )

    fake_emb = _MultilingualFakeEmbeddings()
    sync_res = sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=fake_emb)
    assert sync_res.total_chunks == 1

    stats = get_library_stats(books_dir=books_dir, chroma_db_dir=chroma_dir)
    assert stats.books[0]["book_language"] == "ur"

    # Groundedness check must support Urdu script citations and Urdu overlap
    p = RetrievedPassage(
        book_name="Noor Ul Huda U S",
        file_name="noor-ul-huda-u-s.pdf",
        page_number=1,
        source="books/noor-ul-huda-u-s.pdf",
        chunk_id="id1",
        content="مرشدِ کامل طالب کو تصورِ اسمِ اللہ ذات کی راہ دکھاتا ہے۔",
        score=0.9,
    )
    ok_ur, _ = check_answer_groundedness(
        answer="مرشدِ کامل طالب کو تصورِ اسمِ اللہ ذات کی راہ دکھاتا ہے [Noor Ul Huda U S, Page 1]۔",
        passages=[p],
        question="مرشدِ کامل کی کیا پہچان ہے؟",
    )
    assert ok_ur is True

    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="نور الہدیٰ کے مطابق مرشدِ کامل طالب کو تصورِ اسمِ اللہ ذات کی راہ دکھاتا ہے [Noor Ul Huda U S, Page 1]۔"
                )
            ]
        )
    )
    res = run_agentic_rag(
        question="نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟",
        thread_id="urdu_test",
        use_hybrid=True,
        use_reranker=False,
        embeddings=fake_emb,
        llm=fake_llm,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert res.classification == "book_qa"
    assert res.query_language == "ur"
    assert res.groundedness_ok is True
    assert res.passages[0].book_name == "Noor Ul Huda U S"


def test_cpu_resource_limits_small_batches_and_query_cache(monkeypatch):
    import os

    applied = config.apply_cpu_resource_limits(threads=2, apply_torch=False)
    assert 1 <= applied <= 2
    assert os.environ["OMP_NUM_THREADS"] == str(applied)
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"

    batch_sizes_seen: list[int] = []
    query_calls = 0

    class _FakeVec:
        def __init__(self, vals):
            self._vals = vals

        def tolist(self):
            return list(self._vals)

    class _FakeST:
        def encode(self, inputs, **kwargs):
            nonlocal query_calls
            if isinstance(inputs, list):
                batch_sizes_seen.append(len(inputs))
                return [_FakeVec([1.0, 0.0]) for _ in inputs]
            query_calls += 1
            return _FakeVec([0.5, 0.5])

    emb_module._cached_query_embedding.cache_clear()
    monkeypatch.setattr(emb_module, "_load_sentence_transformer", lambda name: _FakeST())
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local")
    monkeypatch.setattr(config, "EMBED_BATCH_SIZE", 2)

    model = emb_module.MultilingualLocalEmbeddings(model_name="fake-e5", batch_size=2)
    doc_vecs = model.embed_documents(["d1", "d2", "d3", "d4", "d5"])
    assert len(doc_vecs) == 5
    assert batch_sizes_seen == [2, 2, 1]

    # Repeated identical query hits LRU cache instead of recomputing.
    q1 = model.embed_query("مرشد کامل")
    q2 = model.embed_query("مرشد کامل")
    assert q1 == q2
    assert query_calls == 1


def test_sync_library_only_books_and_skips_unchanged_without_embedding(tmp_path: Path, monkeypatch):
    books_dir = tmp_path / "books"
    chroma_dir = tmp_path / "chroma_db"
    cache_dir = tmp_path / "ocr_cache"
    books_dir.mkdir()

    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local")
    monkeypatch.setattr(config, "LOCAL_EMBED_MODEL", "fake-multilingual")
    monkeypatch.setattr(config, "OCR_CACHE_DIR", cache_dir)
    monkeypatch.setattr(config, "ENABLE_LOCAL_OCR", True)

    p1 = books_dir / "asrar-ul-qadri.pdf"
    p2 = books_dir / "noor-ul-huda-u-s.pdf"
    _write_blank_pdf(p1)
    writer2 = PdfWriter()
    writer2.add_blank_page(width=210, height=220)
    with p2.open("wb") as f:
        writer2.write(f)
    save_ocr_cache(sha256_file(p1), {1: "اسرار القادری میں مرشد اور فقر کا ذکر ہے۔"}, cache_dir=cache_dir)
    save_ocr_cache(sha256_file(p2), {1: "نور الہدیٰ میں اسمِ اللہ ذات کی معرفت بیان ہوئی ہے۔"}, cache_dir=cache_dir)

    fake_emb = _MultilingualFakeEmbeddings()
    # Sync ONLY one Urdu book first.
    res1 = sync_library(
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        embeddings=fake_emb,
        only_books=["asrar-ul-qadri.pdf"],
    )
    assert res1.added_books == ["asrar-ul-qadri.pdf"]
    assert res1.total_chunks == 1

    # Sync second book cleanly without deleting the first book.
    res2 = sync_library(
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        embeddings=fake_emb,
        only_books=["noor-ul-huda-u-s.pdf"],
    )
    assert res2.added_books == ["noor-ul-huda-u-s.pdf"]
    assert res2.total_chunks == 2

    # Subsequent full sync avoids loading embeddings or re-indexing unchanged books.
    monkeypatch.setattr(
        "app.services.vector_store.get_embeddings_model",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not load embeddings when up to date!")),
    )
    res_noop = sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir)
    assert res_noop.status_message == "Vector database is already up to date."
    assert len(res_noop.skipped_unchanged) == 2


def test_ocr_checkpoint_saves_each_page_and_retries_failed(tmp_path: Path, monkeypatch):
    from app.services import ocr_service

    pdf_path = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    # Add 2 blank pages; monkeypatch fitz page check so OCR loop runs deterministically without EasyOCR download.
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as f:
        writer.write(f)

    fhash = sha256_file(pdf_path)
    cache_dir = tmp_path / "ocr_cache"

    class _FakePix:
        def tobytes(self, fmt: str = "png"):
            return b"fake-png"

    class _FakePage:
        def get_images(self, full: bool = True):
            return [(1,)]

        def get_drawings(self):
            return []

        def get_pixmap(self, dpi: int = 150):
            return _FakePix()

    class _FakeDoc:
        def __len__(self):
            return 2

        def __getitem__(self, idx: int):
            return _FakePage()

        def close(self):
            pass

    monkeypatch.setitem(__import__("sys").modules, "fitz", type("FakeFitz", (), {"open": staticmethod(lambda p: _FakeDoc())}))
    monkeypatch.setattr(ocr_service, "detect_ocr_capabilities", lambda: {"pymupdf": True, "tesseract": False, "tesseract_urdu": False, "easyocr": True})
    monkeypatch.setattr(config, "OCR_CACHE_FLUSH_EVERY", 1)

    calls: list[tuple[bool, int]] = []
    flushes: list[int] = []
    orig_save = ocr_service.save_ocr_cache

    def _spy_save(file_hash, pages, engine="easyocr", cache_dir=None, failed_pages=None):
        flushes.append(len(pages) + len(failed_pages or {}))
        return orig_save(file_hash, pages, engine=engine, cache_dir=cache_dir, failed_pages=failed_pages)

    monkeypatch.setattr(ocr_service, "save_ocr_cache", _spy_save)

    def _fake_easyocr(png_bytes: bytes, enhance: bool = False) -> str:
        calls.append((enhance, len(calls)))
        # First page succeeds on enhanced retry; second page fails both passes.
        if len(calls) == 1:
            return ""
        if len(calls) == 2:
            return "مرشدِ کامل طالب کو اسمِ اللہ ذات کی تعلیم دیتا ہے۔"
        return ""

    monkeypatch.setattr(ocr_service, "_ocr_image_easyocr", _fake_easyocr)

    results, _ = ocr_service.ocr_pdf_pages(
        pdf_path=pdf_path,
        page_numbers=[1, 2],
        file_hash=fhash,
        cache_dir=cache_dir,
    )
    assert 1 in results and results[1].quality.is_valid is True
    assert 2 not in results
    assert len(flushes) == 2  # Saved after EACH page

    pages, failed = ocr_service.load_ocr_cache_details(fhash, cache_dir=cache_dir)
    assert 1 in pages and 2 in failed

    # Subsequent call skips already cached page 1 and failed page 2 when retry_failed=False.
    calls.clear()
    results2, _ = ocr_service.ocr_pdf_pages(
        pdf_path=pdf_path,
        page_numbers=[1, 2],
        file_hash=fhash,
        cache_dir=cache_dir,
        retry_failed=False,
    )
    assert 1 in results2 and len(calls) == 0


def test_agentic_rag_respects_query_rewrite_and_llm_groundedness_settings(tmp_path: Path, monkeypatch):
    chroma_dir = tmp_path / "chroma_db"
    books_dir = tmp_path / "books"
    cache_dir = tmp_path / "ocr_cache"
    conv_db = tmp_path / "conv.db"
    books_dir.mkdir()

    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local")
    monkeypatch.setattr(config, "LOCAL_EMBED_MODEL", "fake-multilingual")
    monkeypatch.setattr(config, "OCR_CACHE_DIR", cache_dir)
    monkeypatch.setattr(config, "ENABLE_LOCAL_OCR", True)

    pdf_path = books_dir / "noor-ul-huda-u-s.pdf"
    _write_blank_pdf(pdf_path)
    save_ocr_cache(
        sha256_file(pdf_path),
        {1: "نور الہدیٰ کے مطابق مرشدِ کامل طالب کو معرفتِ الٰہی عطا فرماتا ہے۔"},
        cache_dir=cache_dir,
    )

    fake_emb = _MultilingualFakeEmbeddings()
    sync_library(books_dir=books_dir, chroma_db_dir=chroma_dir, embeddings=fake_emb)

    # GenericFakeChatModel yields: (1) initial query rewrite, (2) answer, (3) LLM groundedness verdict
    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="نور الہدیٰ مرشد کامل معرفت الہی"),
                AIMessage(content="مرشدِ کامل طالب کو معرفتِ الٰہی عطا فرماتا ہے [Noor Ul Huda U S, Page 1]۔"),
                AIMessage(content="GROUNDED"),
            ]
        )
    )
    res = run_agentic_rag(
        question="اس کے بارے میں کیا کہا گیا ہے؟",
        thread_id="settings_test",
        use_hybrid=True,
        use_reranker=False,
        use_query_rewrite=True,
        use_llm_groundedness=True,
        min_relevance_score=0.05,
        embeddings=fake_emb,
        llm=fake_llm,
        books_dir=books_dir,
        chroma_db_dir=chroma_dir,
        conversations_db_path=conv_db,
    )
    assert res.groundedness_ok is True
    assert "Noor Ul Huda U S" in res.answer
    assert "مرشد کامل" in res.effective_query


def test_cloud_lightweight_fallback_and_deduplication(tmp_path: Path, monkeypatch):
    from app.services.reranker import rerank_passages
    from app.services.vector_store import deduplicate_vector_store

    chroma_dir = tmp_path / "chroma_db"
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local")
    monkeypatch.setattr(config, "LOCAL_EMBED_MODEL", "fake-multilingual")
    fake_emb = _MultilingualFakeEmbeddings()

    raw_docs = [
        Document(
            page_content="نور الہدیٰ کے مطابق مرشدِ کامل طالب کو معرفتِ الٰہی عطا فرماتا ہے۔",
            metadata={"book_name": "Noor Ul Huda U S", "file_name": "noor.pdf", "source": "books/noor.pdf", "page_number": 5, "book_language": "ur", "page_language": "ur"},
        ),
        Document(
            page_content="نور الہدیٰ کے مطابق مرشدِ کامل طالب کو معرفتِ الٰہی عطا فرماتا ہے۔",
            metadata={"book_name": "Noor Ul Huda U S", "file_name": "noor.pdf", "source": "books/noor.pdf", "page_number": 6, "book_language": "ur", "page_language": "ur"},
        ),
    ]
    # Test splitter deduplication
    dedup_split = split_book_documents(raw_docs, chunk_size=500, chunk_overlap=50, deduplicate=True)
    assert dedup_split.total_chunks == 1

    # Manually insert duplicate chunks to verify deduplicate_vector_store() cleans ChromaDB
    dup_split = split_book_documents(raw_docs, chunk_size=500, chunk_overlap=50, deduplicate=False)
    store = get_chroma_vector_store(embeddings=fake_emb, chroma_db_dir=chroma_dir)
    store.add_documents(dup_split.chunks, ids=[c.metadata["chunk_id"] for c in dup_split.chunks])
    assert store._collection.count() == 2

    removed = deduplicate_vector_store(chroma_db_dir=chroma_dir)
    assert removed == 1
    assert store._collection.count() == 1

    # Simulate lightweight cloud container (PyTorch / sentence-transformers absent)
    monkeypatch.setattr(config, "local_embeddings_available", lambda: False)
    outcome = retrieve_advanced_passages(
        query="مرشدِ کامل کی معرفت",
        k=2,
        use_hybrid=True,
        use_reranker=True,
        use_query_rewrite=False,
        embeddings=None,
        chroma_db_dir=chroma_dir,
    )
    assert len(outcome.passages) == 1
    assert outcome.passages[0].book_name == "Noor Ul Huda U S"
    assert "lightweight multilingual" in outcome.reranker_note

    rerank_res = rerank_passages("مرشد کامل", outcome.passages, top_k=1, enabled=True)
    assert rerank_res.applied is True
    assert rerank_res.model_name == "lightweight-multilingual-lexical"



