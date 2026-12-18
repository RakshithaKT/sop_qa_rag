#  SOP QA RAG Pipeline

A production-oriented **Retrieval-Augmented Generation (RAG)** application built with **FastAPI**, **Docling**, **Qdrant**, **SentenceTransformers**, and **Groq** for querying Standard Operating Procedures (SOPs) and technical PDF documents.

The system features a **stateless, zero-disk-persistence ingestion pipeline** (raw PDFs and intermediate parsed JSONs are never saved to disk), **hybrid retrieval** (Dense semantic + BM25 with Reciprocal Rank Fusion), **Cross-Encoder reranking**, **per-model rate limiting**, and **RAGAS evaluation**.

---

##  Key Features

- **Ephemeral, Layout-Aware PDF Ingestion**:
  - Computes a deterministic SHA-256 `document_id` for every uploaded PDF and checks Qdrant for duplicates before parsing.
  - Parses PDFs in memory via a self-cleaning temporary directory using **Docling** (`ThreadedDoclingParseDocumentBackend`), preserving tables (`MarkdownTableSerializer`) and picture/diagram text (`MarkdownPictureSerializer`).
  - Chunks documents using `HybridChunker` (`BAAI/bge-base-en-v1.5` tokenizer, `MAX_TOKENS=256`) with `PageChunkExpander` and hierarchical heading contextualization.
  - Stores chunks, embeddings, and metadata (`source_document`, `document_id`, `chunk_index`, `page_numbers`, `uploaded_at`, `chunk_hash`) directly in **Qdrant**.
- **Hybrid Retrieval & Reranking**:
  - Combines **Dense Vector Search** (`BAAI/bge-base-en-v1.5`, Cosine similarity, `hnsw_ef=256`) and **BM25 Full-Text Search** using **Reciprocal Rank Fusion (RRF)**.
  - Reranks candidate chunks using a **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) with graceful fallback.
- **Query Routing & Grounded Generation**:
  - Classifies incoming queries with an LLM router (`should_perform_retrieval`) to skip unnecessary vector lookups on general greetings/chit-chat.
  - Generates strictly grounded answers with source citations via **Groq** (`qwen/qwen3.8-27b`).
- **Thread-Safe Per-Model Rate Limiting**:
  - Enforces model-specific `RPM`, `RPD`, `TPM`, and `TPD` quotas via a sliding-window limiter (`rate_limiter.py`) with pre-request token estimation, post-response `usage.total_tokens` reconciliation, reactive `429` exponential backoff, and HTTP `429` + `Retry-After` responses.
- **Vector-DB Document Management**:
  - Built-in web UI (`/delete_pdf_vec`) to inspect all indexed PDFs in Qdrant by `document_id` and purge their chunks, metadata, and embeddings directly.
- **RAGAS Evaluation Suite**:
  - Evaluates `context_precision`, `context_recall`, `faithfulness`, and `answer_relevancy` against a ground-truth dataset.

---

##  System Architecture

```mermaid
flowchart LR
    User["User / Browser"] -->|"POST /upload"| API["FastAPI app"]
    User -->|"POST /llm_endpoint"| API
    User -->|"GET, POST /delete_pdf_vec"| API

    subgraph Ingestion ["Ingestion pipeline"]
        API --> Hash["SHA-256 document ID"]
        Hash --> Dup{"Already indexed?"}
        Dup -->|"No"| Parser["Docling parser"]
        Parser --> Vision["Vision LLM describes pictures"]
        Vision --> Chunker["HybridChunker"]
        Chunker --> Embedder["BGE embedding model"]
    end

    Embedder -->|"chunks + vectors + metadata"| Qdrant[("Qdrant vector DB")]

    subgraph Query ["Query pipeline"]
        API --> Router["Query router (LLM)"]
        Router -->|"needs documents"| Search["Hybrid search: dense + keyword, merged with RRF"]
        Search <--> Qdrant
        Search --> Rerank["Cross-encoder reranker"]
        Rerank --> LLM["Answer generation (LLM)"]
        Router -->|"chit-chat"| LLM
    end

    Limiter["ModelRateLimiter (RPM/RPD/TPM/TPD)"] -.->|"Guards"| Router
    Limiter -.->|"Guards"| Generator
```

---

##  Tech Stack & Models

| Component | Technology / Model | Purpose |
| :--- | :--- | :--- |
| **Web Framework** | FastAPI + Uvicorn | REST API, Web UI, Health checks |
| **Package Manager** | `uv` (`Python >= 3.12`) | Fast, reproducible dependency management |
| **PDF Parsing & Chunking** | Docling + `HybridChunker` | Table/picture-aware layout parsing & token-bounded chunking |
| **Embedding Model** | `BAAI/bge-base-en-v1.5` | 768-dim normalized dense embeddings |
| **Vector Database** | Qdrant | Dense HNSW + BM25 text index + RRF hybrid search |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precision reranking of top hybrid candidates |
| **LLM Provider** | Groq (`qwen/qwen3.8-27b`) | Query classification & grounded answer generation |
| **Evaluation** | RAGAS + `openai/gpt-oss-120b` | Automated RAG quality benchmarking |

---

##  Project Structure

```text
sop_qa_rag/
├── app.py                  # FastAPI app: UI pages and API endpoints
├── main.py                 # Uvicorn entrypoint for local runs
├── config.py               # Settings loaded from environment variables
├── rate_limiter.py         # Per-model rate limiter and 429 retry handling
├── delete_pdf_vec.py       # List and delete indexed documents in Qdrant
├── ingestion/
│   ├── parser.py           # Docling PDF parsing (in memory)
│   ├── chunker.py          # Chunking and serialization
│   └── embedding.py        # Embedding, de-duplication, Qdrant collection setup
├── retrieval/
│   ├── retriever.py        # Hybrid search and reranking
│   └── llm.py              # Query router and answer generation
├── evaluation/
│   ├── evaluator.py        # RAGAS evaluation runner
│   ├── ragas_evaluation_dataset.json
│   └── ragas_evaluation_results.json   # generated by the evaluator
├── templates/
│   ├── index.html          # Main workspace UI
│   └── delete.html         # Document management UI
├── tests/
│   └── check_ingestion.py  # Audit script for chunk files vs Qdrant
├── docs/images/            # README screenshots
├── Dockerfile
├── docker-compose.yml      # App + Qdrant
├── .dockerignore
├── .env.example            # Environment variable template
├── pyproject.toml          # Dependencies
└── uv.lock                 # Locked dependency versions
```

---

##  Configuration

Copy `.env.example` to `.env` and set your credentials:

```env
# Groq API Configuration
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_URL=https://api.groq.com/openai/v1/chat/completions

# Qdrant Vector Database
# Local: http://localhost:6333 | Docker Compose: http://qdrant:6333
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=sop_chunks

# Embedding & Reranking Models
EMBED_MODEL=BAAI/bge-base-en-v1.5
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
BATCH_SIZE=64

# Server Configuration
APP_HOST=0.0.0.0
APP_PORT=8000
```

---

##  Local Development Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd sop_qa_rag
```

### 2. Create your environment file

```bash
cp .env.example .env          # macOS / Linux
Copy-Item .env.example .env   # Windows PowerShell
```

Open `.env` and set at least `GROQ_API_KEY`. Never commit this file (it is already git-ignored).

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Groq API key (required) |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Model for routing, answers and picture descriptions |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant address. Docker Compose overrides it to `http://qdrant:6333` |
| `QDRANT_COLLECTION` | `sop_chunks` | Collection name |
| `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | Embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `BATCH_SIZE` | `64` | Embedding batch size |
| `APP_HOST`, `APP_PORT` | `0.0.0.0`, `8000` | Server address and port |

### 3. Choose how to run it

**Option A: Docker Compose (app + Qdrant)**

```bash
docker compose up --build -d
```

**Option B: Local development (Qdrant in Docker, app on your machine)**

```bash
docker compose up -d qdrant
uv sync
uv run python main.py
```
The web UI and API will be available at `http://localhost:8000`.

---

## 📡 API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Web UI for uploading PDFs and asking questions |
| `POST` | `/upload` (or `/`) | Upload a PDF (`new_pdf`), hash, parse, chunk, and store in Qdrant |
| `POST` | `/llm_endpoint` | Submit `{"query": "..."}` for routed hybrid RAG + Groq answer |
| `GET` | `/delete_pdf_vec` | Web UI listing all indexed documents tracked in Qdrant |
| `POST` | `/delete_pdf_vec` | Delete chunks, metadata, and vectors by `{"document_ids": [...]}` |
| `GET` | `/health` | Container liveness probe (`{"status": "ok", "app": "SOP QA RAG"}`) |

---

## 📊 Evaluation

Run the RAGAS evaluation suite against your indexed Qdrant collection:

```bash
uv run python evaluation/evaluator.py
```

Outputs `context_precision`, `context_recall`, `faithfulness`, and `answer_relevancy` scores to the console and saves detailed results under `evaluation/`.

---

##  Dockerization & Render Deployment Roadmap

> **Status**: Planned (next phase). Below is the target architecture and checklist for containerizing and deploying to **Render**.

### 1. Container Architecture (2 Services)
- **`app` (FastAPI Container)**:
  - Built from a `python:3.12-slim` + `uv` `Dockerfile` (including `libgl1` and `libgomp1` system libraries required by Docling/OpenCV).
  - Excludes `.venv/`, `.env`, `db/`, and evaluation outputs via `.dockerignore`.
- **`qdrant` (Vector DB Container)**:
  - Uses `qdrant/qdrant:latest` with a persistent volume (`qdrant_storage:/qdrant/storage`) or **Qdrant Cloud** when deploying externally.

### 2. Model Weight Caching
To avoid re-downloading ~1.5–2 GB of HuggingFace (`BAAI/bge-base-en-v1.5`, `ms-marco-MiniLM-L-6-v2`) and Docling weights on every container restart:
- Set `HF_HOME=/app/cache/huggingface` and `DOCLING_CACHE_DIR=/app/cache/docling`.
- Pre-warm the weights during the Docker image build or mount a persistent cache disk.

### 3. Deploying on Render
- **Web Service (`app`)**:
  - Connect your repository as a **Docker** Web Service on Render.
  - Set `APP_PORT` / bind Uvicorn to Render's injected `$PORT` environment variable (`--port ${PORT:-8000}`).
  - Configure Render's **Health Check Path** to `/health`.
  - Add secrets (`GROQ_API_KEY`, `QDRANT_URL`, etc.) in Render's Environment Variables dashboard.
- **Vector Database (`qdrant`)**:
  - Either deploy Qdrant as a **Render Private Service** with a **Persistent Disk** mounted at `/qdrant/storage` (connected via internal URL `http://<service-name>:6333`), or connect to **Qdrant Cloud** via `QDRANT_URL` + API key.
- **Scaling Note**:
  - The current `ModelRateLimiter` is in-memory per process. Keep Uvicorn at `--workers 1` on a single instance, or back `rate_limiter.py` with **Redis** if scaling horizontally across multiple workers/instances.
