import hashlib
import html
import logging
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from config import BASE_DIR
from delete_pdf_vec import delete_documents_by_ids, list_indexed_documents
from ingestion.chunker import chunk_docling_document
from ingestion.embedding import document_exists_in_qdrant, embed_and_store_chunks
from ingestion.parser import parse_pdf_bytes
from rate_limiter import RateLimitExceeded
from retrieval.llm import answer_query
from retrieval.memory import session_memory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

app = FastAPI(title="SOP QA RAG API")
TEMPLATES_DIR = BASE_DIR / "templates"


def _render_template(template_name: str, **replacements: str) -> HTMLResponse:
    content = (TEMPLATES_DIR / template_name).read_text(encoding="utf-8")
    for key, value in replacements.items():
        content = content.replace(f"{{{{{key}}}}}", str(value))
    return HTMLResponse(content=content)


@app.get("/health")
def health():
    """Health check probe for container liveness/readiness."""
    return {"status": "ok", "app": "SOP QA RAG"}


@app.get("/documents")
def get_documents():
    """Return all indexed document names and metadata from Qdrant."""
    try:
        docs = list_indexed_documents()
    except Exception:
        docs = []
    return {"documents": docs}


@app.get("/", response_class=HTMLResponse)
def index():
    """Render the main SOP QA RAG workspace UI."""
    try:
        indexed_docs = list_indexed_documents()
    except Exception:
        indexed_docs = []

    indexed_count = len(indexed_docs)
    label = f"{indexed_count} PDF indexed" if indexed_count == 1 else f"{indexed_count} PDFs indexed"

    if indexed_docs:
        doc_items = "\n".join(
            f'<li class="doc-item" title="{html.escape(doc.get("document_id", ""))}">'
            f'<span class="doc-dot"></span>'
            f'<span class="doc-name">{html.escape(doc.get("source_document", "unknown"))}</span>'
            f'</li>'
            for doc in indexed_docs
        )
    else:
        doc_items = '<li class="doc-empty">No documents uploaded yet.</li>'

    return _render_template(
        "index.html",
        INDEXED_COUNT_LABEL=label,
        UPLOADED_DOCS_ITEMS=doc_items,
    )


@app.post("/upload")
async def upload_doc(new_pdf: UploadFile = File(...)):
    """
    1. Read uploaded PDF bytes and compute SHA-256 hash (document_id).
    2. Check if document_id is already indexed in Qdrant (skip re-parsing if present).
    3. Parse PDF in memory -> chunk -> embed -> store chunks, metadata & embeddings in Qdrant.
    Neither raw PDFs nor parsed JSONs are saved to disk.
    """
    content = await new_pdf.read()
    file_hash = hashlib.sha256(content).hexdigest()
    filename = Path(new_pdf.filename or f"{file_hash}.pdf").name

    # Fast duplicate check in Qdrant before parsing
    if document_exists_in_qdrant(file_hash):
        log.info("Document '%s' (ID: %s) already indexed in Qdrant.", filename, file_hash)
        return {
            "status": "success",
            "message": "Document already indexed. No new chunks added.",
            "filename": filename,
            "document_id": file_hash,
            "sha256": file_hash,
            "already_existed": True,
            "total_chunks": 0,
            "new_embeddings_stored": 0,
        }

    # 1. Parse PDF from bytes without saving raw PDF or parsed JSON to disk
    doc, file_hash = parse_pdf_bytes(content, filename=filename)

    # 2. Chunking in memory (HybridChunker)
    chunk_records = chunk_docling_document(
        doc=doc,
        document_id=file_hash,
        source_document=filename,
    )

    # 3. Embedding and storing chunks, metadata & embeddings into Qdrant
    new_points_added = embed_and_store_chunks(chunk_records)

    message = (
        "Document already indexed. No new chunks added."
        if new_points_added == 0
        else f"Document processed successfully. {new_points_added} new chunks stored in vector DB."
    )

    return {
        "status": "success",
        "message": message,
        "filename": filename,
        "document_id": file_hash,
        "sha256": file_hash,
        "already_existed": new_points_added == 0,
        "total_chunks": len(chunk_records),
        "new_embeddings_stored": new_points_added,
    }


@app.post("/llm_endpoint")
def user_query(query_data: Any = Body(...)):
    """
    Accept user query with optional session_id for conversational memory.
    Supports either {"query": "...", "session_id": "..."} or raw string query.
    """
    session_id = None
    if isinstance(query_data, dict):
        query_text = query_data.get("query", "")
        raw_sid = query_data.get("session_id")
        if isinstance(raw_sid, str) and raw_sid.strip():
            session_id = raw_sid.strip()
    elif isinstance(query_data, str):
        query_text = query_data
    else:
        query_text = str(query_data)

    if not query_text.strip():
        return {"error": "Query cannot be empty"}

    try:
        result = answer_query(query_text, session_id=session_id)
        return result
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(int(exc.retry_after) + 1)},
        )


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """Clear conversation memory for the given session_id."""
    cleared = session_memory.clear(session_id)
    return {"status": "success", "session_id": session_id, "cleared": cleared}


@app.get("/delete_pdf_vec", response_class=HTMLResponse)
def delete_pdf_vec_page():
    """
    UI displaying all indexed documents tracked in Qdrant by document_id.
    Allows user to select documents and delete their chunks, metadata, and embeddings directly from Qdrant.
    """
    indexed_docs = list_indexed_documents()

    file_rows = ""
    for doc in indexed_docs:
        doc_id = html.escape(doc.get("document_id", ""))
        short_id = f"{doc_id[:16]}...{doc_id[-8:]}" if len(doc_id) > 24 else doc_id
        source_name = html.escape(doc.get("source_document", "unknown"))
        chunk_count = int(doc.get("chunk_count", 0))
        uploaded_at = html.escape(str(doc.get("uploaded_at", "N/A")))

        file_rows += f"""
        <tr>
            <td class="col-check"><input type="checkbox" name="selected_doc" value="{doc_id}" data-name="{source_name}" class="file-chk"></td>
            <td style="font-weight: 500;">{source_name}</td>
            <td class="col-hash" title="{doc_id}">{short_id}</td>
            <td class="col-chunks">{chunk_count}</td>
            <td class="col-date">{uploaded_at}</td>
        </tr>
        """

    if not file_rows:
        file_rows = """
        <tr>
            <td colspan="5" style="text-align: center; color: #64748b; padding: 28px;">
                No indexed PDF documents found in Qdrant vector database.
            </td>
        </tr>
        """

    return _render_template(
        "delete.html",
        TOTAL_DOCS=str(len(indexed_docs)),
        FILE_ROWS=file_rows,
    )


@app.post("/delete_pdf_vec")
def execute_delete_pdf_vec(payload: dict = Body(...)):
    """
    API endpoint that accepts a list of document_ids to delete,
    and purges their chunks, metadata, and embeddings directly from Qdrant.
    """
    document_ids = payload.get("document_ids") or payload.get("filenames") or []
    if isinstance(document_ids, str):
        document_ids = [document_ids]

    document_ids = [str(d).strip() for d in document_ids if str(d).strip()]
    if not document_ids:
        raise HTTPException(status_code=400, detail="No document_ids provided for deletion.")

    log.info("Executing Qdrant deletion for document_ids: %s", document_ids)
    try:
        results = delete_documents_by_ids(document_ids)
        output_lines = [
            f"Successfully deleted {len(results)} document(s) from Qdrant:",
            *[
                f"  - Document ID: {r.get('document_id', 'unknown')[:16]}... ({r.get('deleted_chunks', 0)} chunk(s) removed)"
                for r in results
            ],
        ]
        return {
            "status": "success",
            "exit_code": 0,
            "output": "\n".join(output_lines),
            "error": "",
            "deleted_document_ids": document_ids,
            "results": results,
        }
    except Exception as e:
        log.exception("Failed to execute Qdrant deletion")
        raise HTTPException(status_code=500, detail=str(e))
