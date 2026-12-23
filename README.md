# Sultan Bahoo Books Assistant – Chat with Your Books

**Your Personal Bilingual Knowledge Library (English & Urdu)**

Sultan Bahoo Books Assistant is a Retrieval-Augmented Generation (RAG) application built with Python, LangChain, ChromaDB, Google Gemini (`gemini-embedding-001` & `gemini-3.5-flash-lite`), and Streamlit. Upload or place PDF books inside `books/`, index them incrementally into a persistent local ChromaDB vector store, ask questions in English or Urdu across one or multiple books, inspect source page citations and excerpts, and generate grounded book summaries.

---

## 1. Problem Statement

Large personal collections of PDF books and research texts are difficult to search semantically. Keyword search misses conceptual phrasing, manual reading across hundreds of pages is slow, and general-purpose chatbots hallucinate without grounding in your exact book pages.

## 2. Project Objectives

- Recursively discover and extract text from personal PDF book libraries while preserving book titles and page numbers.
- Handle scanned/image-only pages, encrypted PDFs, corrupted files, and duplicate copies gracefully.
- Persist vector embeddings locally in ChromaDB without re-indexing unchanged files.
- Answer questions strictly from retrieved book context with inline book and page citations.
- Provide an intuitive Streamlit web interface alongside clean, testable Python services.

## 3. Features

- **Automatic PDF Discovery & Safe Ingestion**: Scans `books/` recursively, detects exact SHA-256 duplicates, flags scanned pages requiring OCR, and isolates corrupted or password-protected PDFs.
- **Configurable Text Chunking**: Uses LangChain `RecursiveCharacterTextSplitter` (default `chunk_size=1000`, `chunk_overlap=200`).
- **Incremental ChromaDB Persistence**: Persists vectors in `data/chroma_db/` with an `index_manifest.json` file that detects added, modified, and removed PDFs.
- **Gemini AI Integration**: Uses `GoogleGenerativeAIEmbeddings` (`gemini-embedding-001`) and `ChatGoogleGenerativeAI` (`gemini-2.5-flash`) through LangChain.
- **Interactive Streamlit UI**:
  - Sidebar with library KPIs, API key status, book scope filter, concise/detailed answer toggle, top-k control, sync, and rebuild controls.
  - Main dashboard KPIs, PDF upload manager, and offline PDF/chunk inspection button.
  - Conversational chat interface with suggested prompts, expandable source citations & text excerpts, and "Explain in more detail" follow-ups.
  - Dedicated Book Summarizer tab with explicit sampled-section coverage disclosure.
- **CLI Companion**: Includes `run.py` / `app/main.py` (`--inspect`, `--sync`, `--ask`, `--lang`) for terminal workflows.

## 4. Technologies Used

- **Language**: Python 3.10+
- **Orchestration**: LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`, `langchain-chroma`, `langchain-google-genai`)
- **Embeddings & LLM**: Google Gemini (`gemini-embedding-001`, `gemini-2.5-flash`)
- **Vector Database**: ChromaDB (`data/chroma_db/`)
- **PDF Processing**: `pypdf` + LangChain `PyPDFLoader`
- **Frontend**: Streamlit
- **Testing**: `pytest` (with mocked embeddings/LLMs and Streamlit `AppTest`)

## 5. RAG Architecture

```text
User Question / Book Filter
        ↓
Gemini Embeddings (gemini-embedding-001)
        ↓
ChromaDB Semantic Similarity Search (data/chroma_db/)
        ↓
Top-K Retrieved Book Passages + Metadata (Book Name, Page, Score)
        ↓
Grounded Prompt Construction (Concise or Detailed)
        ↓
Gemini 2.5 Flash (ChatGoogleGenerativeAI)
        ↓
Grounded Answer + Inline [Book, Page] Citations + Expandable Excerpts
```

## 6. Project Folder Structure

```text
Rag System/
├── books/                          # Personal PDF book library
├── app/
│   ├── main.py                     # CLI & Streamlit launcher
│   ├── config.py                   # Centralized paths, models, & env loading
│   ├── ui/
│   │   └── streamlit_app.py        # Streamlit web interface
│   ├── services/
│   │   ├── pdf_loader.py           # Recursive PDF extraction, OCR & error checks
│   │   ├── text_splitter.py        # RecursiveCharacterTextSplitter + metadata
│   │   ├── embeddings.py           # GoogleGenerativeAIEmbeddings wrapper
│   │   ├── vector_store.py         # Persistent ChromaDB + incremental manifest
│   │   ├── retriever.py            # Semantic retrieval & book sampling
│   │   └── rag_pipeline.py         # Grounded QA & book summarization
│   └── utils/
│       └── helpers.py              # SHA-256 hashing, sanitization, secret masking
├── data/
│   └── chroma_db/                  # Persistent ChromaDB + index_manifest.json
├── tests/
│   ├── test_pdf_loader.py
│   ├── test_chunking.py
│   ├── test_retriever.py
│   ├── test_rag_pipeline.py
│   └── ...
├── .streamlit/config.toml
├── .env                            # Local environment variables (gitignored)
├── .env.example                    # Safe environment template
├── .gitignore
├── requirements.txt
├── run.py
└── README.md
```

## 7. Installation Instructions (Windows PowerShell)

```powershell
# 1. (Recommended) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

## 8. Gemini API Key Configuration

1. Copy `.env.example` to `.env` (already created in this workspace):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` and replace the placeholder with your Google Gemini API key:
   ```env
   GOOGLE_API_KEY=PASTE_YOUR_GEMINI_API_KEY_HERE
   ```
3. Keep `.env` private (`.gitignore` excludes it automatically; never hardcode or share your key).

## 9. How to Run the Application

**Start the Streamlit web application:**
```powershell
streamlit run app/ui/streamlit_app.py
```
Or use the convenience launcher:
```powershell
python run.py
```

**Optional offline PDF & chunk check (no API key required):**
```powershell
python run.py --inspect
```

**Sync books to ChromaDB from the terminal (requires `GOOGLE_API_KEY`):**
```powershell
python run.py --sync
```

## 10. How PDF Ingestion & Vector Database Persistence Work

1. `app/services/pdf_loader.py` recursively scans `books/` for `.pdf` files, computes SHA-256 hashes, extracts pages via `PyPDFLoader`, skips exact duplicates, flags empty/scanned pages requiring OCR, and isolates corrupted or encrypted PDFs without crashing.
2. `app/services/text_splitter.py` splits pages into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) while retaining `book_name`, `file_name`, `page_number`, and deterministic `chunk_id` metadata.
3. `app/services/vector_store.py` persists embeddings in `data/chroma_db/` alongside `index_manifest.json`. On subsequent runs, unchanged PDFs are skipped, deleted PDFs have their chunks removed, and only newly added or modified PDFs are embedded.

## 11. Testing Instructions

Run all automated tests (uses mocked embeddings/LLMs and Streamlit `AppTest`, no Gemini API key required):
```powershell
python -m pytest -v
```

## 12. Future Improvements

- Automatic OCR pipeline (`pytesseract` / `pdf2image`) for scanned image-only PDFs.
- Hybrid BM25 + dense vector re-ranking for improved exact-term lookup.
- Multi-user chat session persistence (SQLite/JSON export).
- Support for EPUB and DOCX books directly inside the Streamlit uploader.
