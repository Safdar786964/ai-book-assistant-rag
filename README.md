# Books Assistant RAG System – Stage 2 (Advanced RAG) & Stage 5 (Agentic RAG)

**Your Personal Bilingual Knowledge Library (English & Urdu)**

Books Assistant RAG System is a modular Retrieval-Augmented Generation (RAG) application built with Python, LangChain, LangGraph, ChromaDB, BM25, Sentence Transformers, Google Gemini (`gemini-embedding-001` & `gemini-3.5-flash-lite`), RAGAS, SQLite, and Streamlit. It supports **Standard RAG**, **Stage 2 Advanced RAG**, and **Stage 5 Agentic RAG** with English and Urdu Q&A, page citations, and free-tier-friendly fallbacks.

---

## 1. Key Capabilities

### Core PDF & Vector Store Pipeline
- **Safe Recursive PDF Ingestion (`app/services/pdf_loader.py`)**: Scans `books/` recursively, detects exact SHA-256 duplicates, unlocks empty-password PDFs, flags scanned/image-only PDFs as **OCR Required**, and isolates encrypted/corrupted files.
- **Chunking (`app/services/text_splitter.py`)**: Splits documents with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`) and deterministic chunk IDs.
- **Persistent Incremental ChromaDB (`app/services/vector_store.py`)**: Stores embeddings in `data/chroma_db/` with `index_manifest.json` tracking added, modified, and removed PDFs, plus `429` rate-limit retries and resumable batching.

### Stage 2 — Advanced RAG
- **LLM-Based Query Rewriting (`app/services/query_rewriter.py`)**: Converts conversational follow-ups and bilingual queries into standalone search queries (toggleable to save free-tier RPM).
- **BM25 Lexical Search (`app/services/bm25_retriever.py`)**: Multilingual English/Urdu (`[\u0600-\u06FF]+`) BM25 index built locally over existing ChromaDB chunks with zero API calls.
- **Hybrid Search + Reciprocal Rank Fusion (`app/services/retriever.py`)**: Combines ChromaDB vector results and BM25 lexical results using RRF (`score = sum(w / (60 + rank))`).
- **Local Cross-Encoder Re-Ranking (`app/services/reranker.py`)**: Re-ranks candidate passages locally using `sentence-transformers` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with graceful fallback if offline.
- **RAG Evaluation (`app/services/evaluator.py`)**: Supports **RAGAS** (`Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithoutReference`) alongside zero-API offline heuristic grounding checks.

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
[Stage 2 Hybrid Retrieval]
  ├─ Optional LLM Query Rewrite
  ├─ ChromaDB Vector Search (gemini-embedding-001)
  ├─ Local BM25 Search (rank_bm25)
  ├─ Reciprocal Rank Fusion (RRF)
  └─ Local CrossEncoder Re-Ranking (sentence-transformers)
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
| `app/services/bm25_retriever.py` | Local multilingual BM25 index over `data/chroma_db/` chunks |
| `app/services/query_rewriter.py` | Gemini query rewriting with rate-limit fallback |
| `app/services/reranker.py` | Local `CrossEncoder` re-ranking (`sentence-transformers`) |
| `app/services/retriever.py` | RRF fusion + `retrieve_advanced_passages` orchestrator |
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

# 2. Install all dependencies
pip install -r requirements.txt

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

# Incremental index sync to ChromaDB (requires GOOGLE_API_KEY)
python run.py --sync

# Ask via Agentic RAG (default), Advanced RAG, or Standard RAG
python run.py --ask "What does Sultan Bahoo say about Faqr?" --mode agentic
python run.py --ask "سلطان باہو کے نزدیک فقر کیا ہے؟" --mode advanced --lang urdu
```

---

## 6. Testing Instructions

Run the complete test suite (uses mocked embeddings/LLMs and isolated `tmp_path` SQLite/ChromaDB stores — zero API calls required):
```powershell
python -m pytest -v
```
