#  SOP QA RAG Pipeline
# SOP QA RAG Pipeline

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
A Retrieval-Augmented Generation (RAG) web app that answers questions about your PDF documents, with hybrid search, reranking and cited sources.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Screenshots](#screenshots)
4. [Architecture](#architecture)
5. [Tech Stack](#tech-stack)
6. [Project Structure](#project-structure)
7. [Prerequisites](#prerequisites)
8. [Installation and Setup](#installation-and-setup)
9. [Usage](#usage)
10. [API Documentation](#api-documentation)
11. [Evaluation and Results](#evaluation-and-results)
12. [Future Improvements](#future-improvements)
13. [Contributing](#contributing)
14. [License](#license)
15. [Acknowledgements and References](#acknowledgements-and-references)

---

## Overview

Standard Operating Procedures (SOPs) and technical papers are long, full of tables and diagrams, and hard to search with plain keyword search. This project lets you upload PDFs and ask questions in natural language. Answers are generated only from the uploaded documents, and the source file is shown with each answer.

How it works in short:

1. **Ingest:** an uploaded PDF is parsed (text, tables, pictures), split into chunks, converted to embeddings, and stored in the Qdrant vector database.
2. **Retrieve:** a question is matched against the stored chunks using both semantic (vector) search and keyword search, and the best candidates are reranked.
3. **Answer:** the top chunks are given to an LLM (via Groq), which writes an answer based only on that context.

The app does not keep the uploaded PDFs or intermediate parsed files on disk. Everything that matters lives in Qdrant.

---

## Features

- **Layout-aware PDF parsing** with Docling: text, tables and pictures are detected. Pictures are described by a vision-capable LLM so diagrams become searchable text.
- **Structure-aware chunking:** chunks are capped at 256 tokens, carry their heading hierarchy, and table chunks repeat the table header.
- **Hybrid retrieval:** dense vector search and keyword (full-text) search are merged with Reciprocal Rank Fusion (RRF).
- **Cross-encoder reranking** of the merged candidates before they reach the LLM.
- **Query router:** greetings and chit-chat skip document search.
- **Source citations:** each answer lists the PDFs it was based on.
- **Duplicate protection:** every PDF gets a SHA-256 document ID, and re-uploading the same file is detected before any parsing happens.
- **Document management:** list all indexed PDFs and delete a document's chunks, metadata and embeddings from Qdrant by document ID.
- **Per-model rate limiting** for Groq (requests and tokens per minute and per day), with retry on 429 responses.
- **RAGAS evaluation** script for retrieval and answer quality.
- **Docker Compose setup** that runs the app and Qdrant together.

---

## Screenshots

### Main workspace: asking a question

The left sidebar lists the indexed documents. The query box is on top, and the formatted answer appears below it.

![Main workspace with a detailed answer](docs/images/query-answer-detailed.jpg)

### Answer with sources

Answers are rendered as headings and bullet points, and the source PDFs are shown as tags under the answer.

![Answer with cited sources](docs/images/query-answer-sources.jpg)

### Uploading a document

The upload box sits below the answer. After indexing finishes, a confirmation message is shown.

![Upload section with success message](docs/images/upload-success.png)

### Managing indexed documents

The delete page lists every indexed PDF with its document ID (SHA-256), chunk count and upload time. Selected documents are removed from Qdrant.

![Delete PDFs and vector embeddings page](docs/images/delete-documents.png)

---

##  System Architecture
## Architecture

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
    Limiter["Rate limiter"] -.-> Router
    Limiter -.-> LLM
```

**Component notes**

| Stage | What happens |
|---|---|
| Parsing | Docling detects layout, reads tables and runs OCR where needed. Detected pictures are sent to a vision-capable LLM on Groq (only if `GROQ_API_KEY` is set). |
| Chunking | `HybridChunker` splits by document structure first, then by token count (max 256, using the BGE tokenizer). Tables and picture descriptions are serialized to text. |
| Embedding | `BAAI/bge-base-en-v1.5` produces 768-dimension normalized vectors (the model accepts up to 512 input tokens). Chunks are stored with their metadata in Qdrant. |
| Retrieval | About 20 candidates are fetched (dense + keyword), merged with RRF, then reranked. The top 5 chunks go to the LLM. |
| Generation | The LLM is told to answer only from the supplied context and to say when the information is not available. |

---

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.12+ |
| Web framework | FastAPI, Uvicorn |
| Frontend | Plain HTML, CSS and JavaScript (no framework) |
| PDF parsing and chunking | Docling (`HybridChunker`) |
| Embeddings | `BAAI/bge-base-en-v1.5` via sentence-transformers |
| Vector database | Qdrant |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM provider | Groq (`qwen/qwen3.8-27b` by default) |
| Evaluation | RAGAS, with `openai/gpt-oss-120b` as the judge |
| Packaging | `uv`, Docker, Docker Compose |

---

##  Project Structure
## Project Structure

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
## Prerequisites

- **Docker** with Docker Compose (for the Docker setup), or **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/) (for local development)
- A **Groq API key** (free tier available at https://console.groq.com)
- **Memory and disk:** the parser and models run on CPU and need a few GB of RAM. Plan for several GB of free disk for the image and the downloaded models. The first run downloads about 1.5 to 2 GB of model files.
- Optional: a Hugging Face token (`HF_TOKEN`) for faster model downloads. Without it you will see an "unauthenticated requests" warning, which is harmless.

---

##  Local Development Setup
## Installation and Setup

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

##  API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Web UI for uploading PDFs and asking questions |
| `POST` | `/upload` (or `/`) | Upload a PDF (`new_pdf`), hash, parse, chunk, and store in Qdrant |
| `POST` | `/llm_endpoint` | Submit `{"query": "..."}` for routed hybrid RAG + Groq answer |
| `GET` | `/delete_pdf_vec` | Web UI listing all indexed documents tracked in Qdrant |
| `POST` | `/delete_pdf_vec` | Delete chunks, metadata, and vectors by `{"document_ids": [...]}` |
| `GET` | `/health` | Container liveness probe (`{"status": "ok", "app": "SOP QA RAG"}`) |

---

##  Evaluation

Run the RAGAS evaluation suite against your indexed Qdrant collection:

---

## Usage

1. Open **http://localhost:8000** in your browser (use `localhost`, not `0.0.0.0`).
2. **Upload documents:** choose a PDF and click **Upload docs**. When it finishes you will see "Document '...' successfully uploaded" and the file appears in the **Uploaded documents** sidebar. Large PDFs can take several minutes on CPU, especially if they contain many pictures.
3. **Ask a question:** type it in the query box and click **Submit Query**. The answer is shown with the source PDFs.
4. **Delete documents:** click **Delete PDFs & Vectors**, tick the documents, and click **Execute Deletion**. This removes their chunks, metadata and embeddings from Qdrant.

Useful commands:

```bash
docker compose ps                 # check container status
docker compose logs -f app        # follow app logs
docker compose down               # stop (data stays in volumes)
docker compose up --build -d      # rebuild after code changes
```

Other addresses: health check at `http://localhost:8000/health`, Qdrant dashboard at `http://localhost:6333/dashboard`.

**Data and caching:** vectors are stored in the `qdrant_storage` volume, and downloaded models in the `model_cache` volume, so neither is lost on restart. `docker compose down -v` deletes both.

---

## API Documentation

Interactive docs are also available at `http://localhost:8000/docs`.

### `GET /health`

Liveness check.

```json
{ "status": "ok", "app": "SOP QA RAG" }
```

### `POST /upload`

Upload and index one PDF. Send `multipart/form-data` with a file field named `new_pdf`.

```bash
curl -X POST http://localhost:8000/upload -F "new_pdf=@my_document.pdf"
```

Response:

```json
{
  "status": "success",
  "message": "Document processed successfully. 119 new chunks stored in vector DB.",
  "filename": "my_document.pdf",
  "document_id": "e039fd66f81806a6...",
  "sha256": "e039fd66f81806a6...",
  "already_existed": false,
  "total_chunks": 119,
  "new_embeddings_stored": 119
}
```

If the same file was already indexed, `already_existed` is `true` and nothing is re-processed.

### `POST /llm_endpoint`

Ask a question.

```bash
curl -X POST http://localhost:8000/llm_endpoint \
  -H "Content-Type: application/json" \
  -d '{"query": "How many articles were finally selected for detailed analysis?"}'
```

Response:

```json
{
  "answer": "Based on the provided context, 30 articles were finally selected ...",
  "retrieval_performed": true,
  "sources": ["s11831-026-10648-x.pdf"]
}
```

`retrieval_performed` is `false` for greetings and chit-chat. If the rate limit for the model is reached, the endpoint returns HTTP `429` with a `Retry-After` header.

### `GET /documents`

List indexed documents.

```json
{
  "documents": [
    {
      "document_id": "f16120d7bfcc2b47...",
      "source_document": "s11831-026-10648-x.pdf",
      "chunk_count": 230,
      "uploaded_at": "2026-12-16 07:12 UTC"
    }
  ]
}
```

### `POST /delete_pdf_vec`

Delete documents (chunks, metadata and embeddings) by document ID.

```bash
curl -X POST http://localhost:8000/delete_pdf_vec \
  -H "Content-Type: application/json" \
  -d '{"document_ids": ["f16120d7bfcc2b47..."]}'
```

Response (shortened):

```json
{
  "status": "success",
  "output": "Successfully deleted 1 document(s) from Qdrant: ...",
  "deleted_document_ids": ["f16120d7bfcc2b47..."],
  "results": [{ "document_id": "f16120d7bfcc2b47...", "deleted": true, "deleted_chunks": 230 }]
}
```

### Web pages

| Endpoint | Description |
|---|---|
| `GET /` | Main workspace (upload, ask, document sidebar) |
| `GET /delete_pdf_vec` | Document management page |

---

## Evaluation and Results

The system is evaluated with [RAGAS](https://github.com/explodinggradients/ragas) on a dataset of 20 question and reference-answer pairs ([`evaluation/ragas_evaluation_dataset.json`](evaluation/ragas_evaluation_dataset.json)).

**Method**

1. For each question, the retriever returns the top 5 chunks (same hybrid search and reranking as the app).
2. Qwen on Groq writes an answer from those chunks.
3. RAGAS scores the results with `openai/gpt-oss-120b` as the judge and the local BGE model for embedding similarity.

| Metric | What it measures |
|---|---|
| Context precision | Whether the relevant chunks are ranked near the top of the retrieved set |
| Context recall | Whether the retrieved chunks contain what is needed to produce the reference answer |
| Faithfulness | Whether the answer is supported by the retrieved chunks |
| Answer relevancy | Whether the answer addresses the question |

All metrics range from 0 to 1 (higher is better).

**Latest saved run** (generated locally in `evaluation/ragas_evaluation_results.csv`, which is git-ignored and so not in the repository):

| Metric | Mean score |
|---|---|
| Context precision | 0.76 |
| Context recall | 0.56 |
| Faithfulness | 0.72 |
| Answer relevancy | 0.51 |

> **Note:** in this run, 6 to 7 of the 20 rows have no score for each metric (the judge LLM timed out or returned unparseable output, likely due to Groq rate limits). Means are computed over the rows that were scored, so treat them as indicative rather than final. Re-running with a higher-quota judge model should give fuller results.

To run the evaluation yourself (needs Qdrant running with your documents indexed and a valid `GROQ_API_KEY`):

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
uv run python evaluation/evaluator.py --limit 3     # quick test on 3 questions
```

Results are written to `evaluation/ragas_evaluation_results.csv` and `.json`.

---

## Future Improvements

- **Security for public hosting:** authentication for upload, query and delete, plus per-user rate limits.
- **Managed Qdrant support:** add an API key option so the app can use Qdrant Cloud.
- **Background ingestion:** process large PDFs in a background job so uploads do not block the server.
- **Smaller deployment image:** use a CPU-only PyTorch build.
- **Chunk safety net:** detect chunks longer than the embedding model's 512-token limit and split them before embedding.
- **Richer citations:** show page numbers (already stored) next to each source.
- **Shared rate limiter:** back the limiter with Redis so limits hold across multiple workers.
- **Rate-limit picture descriptions:** route Docling's vision calls through the same limiter.
- **Testing:** unit and integration tests with CI.
- **Evaluation:** use reference contexts for retrieval metrics and re-run with complete judge results.

---

## Contributing

Contributions are welcome.

1. Fork the repository and create a branch: `git checkout -b feature/your-change`
2. Set up the project locally (see [Installation and Setup](#installation-and-setup)).
3. Make your changes, keeping each pull request focused on one topic.
4. Check that the app starts and the main flows work (upload, ask, delete). If you change retrieval or generation, run the evaluation script and include the before and after scores.
5. Open a pull request describing what changed and why.

Please do not commit `.env` files, API keys or private documents.

---

## License

A license has not been added to this repository yet. Until one is added, all rights are reserved by the author. Add a `LICENSE` file (for example MIT or Apache-2.0) and update this section before accepting outside contributions.

---

## Acknowledgements and References

**Tools and models**

- [Docling](https://github.com/docling-project/docling) for PDF parsing and hybrid chunking
- [Qdrant](https://qdrant.tech/) vector database
- [BAAI `bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) embedding model
- [Sentence-Transformers](https://www.sbert.net/) and the [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) reranker
- [Groq](https://groq.com/) for LLM inference
- [RAGAS](https://github.com/explodinggradients/ragas) for evaluation
- [FastAPI](https://fastapi.tiangolo.com/) and [uv](https://docs.astral.sh/uv/)

**Papers**

- Auer et al., *Docling Technical Report*, 2024 (arXiv:2408.09869)
- Xiao et al., *C-Pack: Packaged Resources To Advance General Chinese Embedding* (BGE), 2023 (arXiv:2309.07597)
- Cormack, Clarke and Buettcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009
- Es et al., *RAGAs: Automated Evaluation of Retrieval Augmented Generation*, 2023 (arXiv:2309.15217)
