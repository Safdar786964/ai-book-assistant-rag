---
title: Books Assistant RAG System
emoji: 📚
colorFrom: green
colorTo: teal
sdk: docker
app_port: 8501
pinned: false
short_description: Bilingual English & Urdu Agentic RAG Book Assistant
---

# Books Assistant RAG System – Stage 2 (Advanced RAG) & Stage 5 (Agentic RAG)

**Your Personal Bilingual Knowledge Library (English & Urdu)**

Books Assistant RAG System is a modular bilingual Retrieval-Augmented Generation (RAG) application built with Python, LangChain, LangGraph, ChromaDB, BM25, Sentence Transformers (`intfloat/multilingual-e5-small` & `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), PyMuPDF + EasyOCR/Tesseract local Urdu OCR, Google Gemini (`gemini-3.5-flash-lite`), RAGAS, SQLite, and Streamlit. It supports **Standard RAG**, **Stage 2 Advanced RAG**, and **Stage 5 Agentic RAG** with English, Urdu, and cross-language Q&A, page citations, and CPU-friendly local retrieval.

---

## 1. Key Capabilities

### Core PDF, Multilingual OCR & Vector Store Pipeline
- **Safe Recursive PDF Ingestion (`app/services/pdf_loader.py`)**: Scans `books/` recursively, detects exact SHA-256 duplicates, compares `PyMuPDF` and `PyPDFLoader` output using Urdu readability/quality checks, unlocks empty-password PDFs, and isolates encrypted/corrupted files.
- **Urdu/English RTL Normalization & OCR (`app/services/urdu_text.py`, `app/services/ocr_service.py`)**: Repairs visually reversed presentation-form RTL text runs, normalizes Arabic/Urdu character variants for BM25, filters corrupted fragments, and runs sequential 1-page-at-a-time cached local OCR (`data/ocr_cache/`, flushed after every single page with automatic contrast-enhanced retries for failed pages) on scanned PDFs via Tesseract (`urd+eng`) or EasyOCR (`['ur', 'en']`).
- **Chunking (`app/services/text_splitter.py`)**: Splits documents with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`) and deterministic chunk IDs while preserving book/page language, quality score, and extraction method.
- **Persistent Multilingual ChromaDB (`app/services/vector_store.py`)**: Uses local CPU-friendly **`intfloat/multilingual-e5-small`** embeddings by default (`EMBEDDING_BACKEND=local`, configurable to `BAAI/bge-m3` or `gemini`), stores vectors in `data/chroma_db/`, tracks model changes in `index_manifest.json`, and automatically rebuilds when the embedding model changes.

### Stage 2 — Multilingual Advanced RAG
- **LLM-Based Query Rewriting (`app/services/query_rewriter.py`)**: Converts conversational follow-ups and bilingual queries into standalone search queries (toggleable to save free-tier RPM).
- **BM25 Lexical Search (`app/services/bm25_retriever.py`)**: Normalizes Urdu/Arabic script variants and strips diacritics before BM25 tokenization with optional language filtering.
- **Language-Aware Dual-Pool Hybrid Search + RRF (`app/services/retriever.py`)**: Detects query language (`ur` / `en` / `mixed`) and explicitly requested book titles (including Urdu aliases like `"نور الہدیٰ"`), retrieves a larger candidate pool (`RETRIEVAL_CANDIDATE_K=30`) with language-balanced Urdu pools so English books do not dominate Urdu queries, and fuses via RRF (`score = sum(w / (60 + rank))`).
- **Multilingual Cross-Encoder Re-Ranking (`app/services/reranker.py`)**: Re-ranks candidates locally on CPU using `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`.
- **Configurable Laptop CPU & Agent Settings**: Caps `CPU_THREADS=2`, `EMBED_BATCH_SIZE=8`, `CHROMA_ADD_BATCH_SIZE=16`, `RERANK_BATCH_SIZE=8`, and `OCR_MAX_IMAGE_SIDE=1100`, and exposes LangGraph settings (`use_query_rewrite`, `use_llm_groundedness`, `max_retries`, `min_relevance_score`, `max_iterations`) in both `.env` and the Streamlit sidebar.

### Stage 5 — Agentic RAG
- **LangGraph Workflow (`app/services/agentic_rag.py`)**: Stateful graph with strict `max_iterations` (`10`) and `max_retries` (`1`) bounds to prevent infinite loops.
- **Intelligent Question Classification**: Routes queries into `greeting_or_meta`, `book_summary`, `book_search`, `out_of_scope`, or `book_qa`.
- **Specialized Tools**: `book_search_tool`, `question_answering_tool`, and `book_summarization_tool`.
- **Conditional Routing & Retrieval Retries**: Automatically rewrites and retries retrieval when passages are empty or below relevance threshold.
- **Answer-Groundedness Checking**: Verifies citations and context overlap (plus optional LLM faithfulness check) before returning answers, or responds safely when information is unavailable in English or Urdu.
- **SQLite Conversation Memory (`app/services/memory.py`)**: Persists LangGraph checkpoints (`SqliteSaver`) and multi-thread chat history + source passages in `data/conversations.db`.

---

## 2. Architecture & Workflow

```text
User Question (English or Urdu)
        │
        ▼
[LangGraph Classifier] ──► greeting_or_meta ──► Library Overview
        │              ──► out_of_scope     ──► Safe Refusal (EN / UR)
        │              ──► book_summary     ──► Book Summarization Tool
        ▼
[Stage 2 Multilingual Hybrid Retrieval]
  ├─ Query Language & Requested Book Detection (EN / UR / Book Aliases)
  ├─ Optional LLM Query Rewrite
  ├─ ChromaDB Multilingual Vector Search (intfloat/multilingual-e5-small)
  ├─ Local Urdu-Normalized BM25 Search + Urdu Dual-Pool Balance
  ├─ Reciprocal Rank Fusion (RRF, candidate_k=30)
  └─ Local Multilingual CrossEncoder Re-Ranking (mmarco-mMiniLMv2-L12-H384-v1)
        │
        ▼
[Conditional Check] ──(empty / low relevance)──► Query Rewrite & Retry
        │
        ▼
[Gemini 3.5 Flash Lite Generation] (with SQLite Conversation History)
        │
        ▼
[Groundedness Verification] ──(ungrounded & retries left)──► Retry
        │
        ▼
Final Grounded Answer + Inline [Book Name, Page X] Citations + Trace
```

---

## 3. Newly Added & Updated Modules

| Module | Role |
| :--- | :--- |
| `app/services/urdu_text.py` | Urdu RTL presentation-form repair, script normalization, quality scoring |
| `app/services/ocr_service.py` | Local PyMuPDF + Tesseract/EasyOCR Urdu/English OCR with disk cache |
| `app/services/bm25_retriever.py` | Local Urdu-normalized BM25 index over `data/chroma_db/` chunks |
| `app/services/query_rewriter.py` | Gemini query rewriting with rate-limit fallback |
| `app/services/reranker.py` | Local multilingual `CrossEncoder` re-ranking (`sentence-transformers`) |
| `app/services/retriever.py` | Language/book analyzer, dual-pool RRF fusion, `retrieve_advanced_passages` |
| `app/services/evaluator.py` | RAGAS + offline zero-API RAG quality evaluation |
| `app/services/memory.py` | SQLite conversation threads + LangGraph `SqliteSaver` |
| `app/services/agentic_rag.py` | LangGraph router, tools, retries, groundedness check, loop bounds |
| `app/ui/streamlit_app.py` | 4-tab Streamlit UI (Chat, Library, Summarizer, Evaluation) + thread sidebar |

---

## 4. Installation Instructions (Windows PowerShell)

```powershell
# 1. (Recommended) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install full local dependencies (includes local E5 embeddings, CrossEncoder, EasyOCR, RAGAS)
pip install -r requirements-local.txt
# (Or install lightweight cloud-only dependencies via: pip install -r requirements.txt)

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env and replace PASTE_YOUR_GEMINI_API_KEY_HERE with your GOOGLE_API_KEY
```

---

## 5. How to Run

**Start the Streamlit web application:**
```powershell
streamlit run app/ui/streamlit_app.py
```
Or via the root launcher:
```powershell
python run.py
```

**CLI options (`run.py` / `app/main.py`):**
```powershell
# Offline PDF & chunk inspection (no API key needed)
python run.py --inspect

# Test OCR & indexing on one Urdu book first (CPU-limited, small batches)
python run.py --sync --book "asrar-ul-qadri.pdf" --threads 2 --batch-size 8 --ocr-pages 5

# Incremental index sync to ChromaDB (skips unchanged books with zero re-indexing)
python run.py --sync

# Rebuild vector database from scratch (required after switching embedding models)
python run.py --rebuild

# Retry any previously failed OCR pages while completing remaining OCR sequentially
python run.py --ocr-all --retry-failed --threads 2 --batch-size 8

# Run multilingual evaluation (add --eval-ragas for RAGAS LLM metrics)
python run.py --eval
python run.py --eval --eval-ragas

# Ask via Agentic RAG (default), Advanced RAG, or Standard RAG
python run.py --ask "نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟" --mode agentic --lang urdu
python run.py --ask "What does Sultan Bahoo say about Faqr?" --mode agentic
```

---

## 5B. Deploy to Streamlit Community Cloud

`requirements.txt` is optimized for Streamlit Community Cloud (< 1 GB RAM, no PyTorch or EasyOCR downloads). Pre-indexed vectors in `data/chroma_db/` are loaded directly at startup without triggering OCR or rebuilds.

1. Push the repository to GitHub (`.env`, `.streamlit/secrets.toml`, and `books/*.pdf` remain excluded via `.gitignore`).
2. Open **https://share.streamlit.io** -> **Create app** -> select your repository (`main` branch).
3. Set **Main file path** to **`app/ui/streamlit_app.py`** (or `streamlit_app.py`).
4. Under **Advanced settings**:
   - Choose **Python 3.11** (recommended) or `3.10`.
   - Paste these **Secrets**:
     ```toml
     GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
     CLOUD_MODE = "true"
     EMBEDDING_BACKEND = "gemini"
     ENABLE_LOCAL_OCR = "false"
     ENABLE_RERANKER = "true"
     ```
     *(When `sentence-transformers` is absent on cloud, retrieval and reranking automatically use the zero-PyTorch Urdu-normalized BM25 + RRF + lightweight multilingual lexical reranker over the pre-indexed `data/chroma_db/`.)*
5. Click **Deploy**.

---

## 6. Testing Instructions

Run the complete test suite (uses mocked embeddings/LLMs and isolated `tmp_path` SQLite/ChromaDB stores — zero API calls required):
```powershell
python -m pytest -v
```
