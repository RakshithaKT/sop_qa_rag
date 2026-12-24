import logging
from typing import Any

from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import (
    EMBED_MODEL_NAME,
    QDRANT_COLLECTION as COLLECTION_NAME,
    QDRANT_URL,
    RERANKER_MODEL_NAME,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

_client = None
_embedding_model = None
_reranker = None


def get_qdrant_client() -> QdrantClient:
    """Lazy-load the Qdrant client."""
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)
    return _client


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load the embedding model with local cache preference."""
    global _embedding_model
    if _embedding_model is None:
        try:
            _embedding_model = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)
        except Exception:
            _embedding_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedding_model


def get_reranker() -> CrossEncoder | None:
    """Lazy-load the CrossEncoder reranker with local cache preference."""
    global _reranker
    if _reranker is None:
        try:
            _reranker = CrossEncoder(RERANKER_MODEL_NAME, local_files_only=True)
            log.info("Loaded CrossEncoder reranker from local cache: %s", RERANKER_MODEL_NAME)
        except Exception:
            try:
                _reranker = CrossEncoder(RERANKER_MODEL_NAME)
                log.info("Loaded CrossEncoder reranker: %s", RERANKER_MODEL_NAME)
            except Exception as e:
                log.warning("Could not load CrossEncoder reranker '%s': %s. Fallback enabled.", RERANKER_MODEL_NAME, e)
                _reranker = None
    return _reranker


def __getattr__(name: str) -> Any:
    """Module-level backwards compatibility attributes."""
    if name == "client":
        return get_qdrant_client()
    if name == "embedding_model":
        return get_embedding_model()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def query_embedding(query: str) -> list[float]:
    """Generate dense normalized query vector."""
    model = get_embedding_model()
    query_embeddings = model.encode(
        query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return query_embeddings.tolist()


def rerank_chunks(query: str, chunks: list[dict], top_k: int = 6) -> list[dict]:
    """
    Rerank a list of retrieved chunks using a Cross-Encoder model.
    Attaches 'rerank_score' to each chunk, preserves 'initial_score',
    and sorts descending by rerank score.
    Returns top_k chunks.
    """
    if not chunks:
        return []

    reranker = get_reranker()
    if reranker is None or len(chunks) <= 1:
        return chunks[:top_k]

    pairs = [[query, chunk.get("text", "")] for chunk in chunks]
    try:
        scores = reranker.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk["initial_score"] = chunk.get("score")
            chunk["rerank_score"] = float(score)
            chunk["score"] = float(score)

        reranked = sorted(chunks, key=lambda x: x["score"], reverse=True)
        return reranked[:top_k]
    except Exception as e:
        log.warning("Reranking failed: %s. Preserving original retrieval order.", e)
        return chunks[:top_k]


def filter_context_chunks(
    chunks: list[dict],
    max_context_tokens: int = 1100,
    min_rerank_score: float | None = None,
    dedup_threshold: float = 85.0,
) -> list[dict]:
    """
    Reduce context tokens before sending chunks to the LLM by applying:
    1. Optional reranker score thresholding (when 'rerank_score' is present).
    2. Near-duplicate removal using rapidfuzz text similarity.
    3. Hard context token budget (always keeps at least the top-1 chunk).
    """
    if not chunks:
        return []

    try:
        from rapidfuzz import fuzz
    except ImportError:
        fuzz = None

    try:
        from rate_limiter import estimate_tokens
    except ImportError:
        def estimate_tokens(text: str, max_completion_tokens: int = 0) -> int:
            return (max(1, len(text) // 4) if text else 0) + max(0, max_completion_tokens)

    selected: list[dict] = []
    used_tokens = 0

    for chunk in chunks:
        text = chunk.get("text", "").strip()
        if not text:
            continue

        # 1. Reranker score threshold (never drop the top-1 chunk)
        if (
            selected
            and min_rerank_score is not None
            and "rerank_score" in chunk
            and chunk["rerank_score"] < min_rerank_score
        ):
            continue

        # 2. Near-duplicate removal
        if fuzz is not None and selected:
            is_duplicate = any(
                fuzz.ratio(text, prev.get("text", "")) >= dedup_threshold
                for prev in selected
            )
            if is_duplicate:
                continue

        # 3. Hard context token budget (always keep at least the top-1 chunk)
        chunk_tokens = estimate_tokens(text)
        if selected and max_context_tokens > 0 and (used_tokens + chunk_tokens) > max_context_tokens:
            break

        selected.append(chunk)
        used_tokens += chunk_tokens

    return selected


def context_retriever(
    query: str,
    top_k: int = 5,
    rerank: bool = True,
    candidate_k: int = 20,
    max_context_tokens: int = 1100,
    min_rerank_score: float | None = None,
    dedup_threshold: float = 85.0,
) -> list[dict]:
    """
    Hybrid retrieval (Dense semantic + BM25 full-text with RRF) followed by Cross-Encoder reranking
    and token-budget filtering (score threshold, deduplication, max token cap).

    1. Fetches candidate_k candidate chunks from Qdrant using Reciprocal Rank Fusion.
    2. If rerank=True, reranks all candidates using CrossEncoder against the user query.
    3. Filters chunks by optional rerank score threshold, near-duplicate overlap, and token budget.
    4. Returns up to top_k highest scoring chunks within the budget.
    """
    dense_vector = query_embedding(query)

    # Fetch larger candidate pool for reranker to evaluate
    fetch_limit = max(candidate_k, top_k * 3, 15)

    client = get_qdrant_client()
    results = client.query_points(
        collection_name=COLLECTION_NAME,

        prefetch=[
            # 1. Dense semantic search
            models.Prefetch(
                query=dense_vector,
                limit=fetch_limit,
                params=models.SearchParams(
                    hnsw_ef=256,
                    exact=False
                ),
            ),

            # 2. BM25 full-text search
            models.Prefetch(
                query=models.TextQuery(text=query),
                using="text",
                limit=fetch_limit,
            ),
        ],

        # 3. Reciprocal Rank Fusion
        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),

        limit=fetch_limit,
        with_payload=True,
    )

    chunks = []
    for point in results.points:
        if point.payload and "text" in point.payload:
            chunks.append({
                "text": point.payload["text"],
                "source": point.payload.get("source_document", "unknown"),
                "score": point.score,
                "document_id": point.payload.get("document_id"),
                "chunk_index": point.payload.get("chunk_index"),
                "page_numbers": point.payload.get("page_numbers"),
            })

    print(f"Initial hybrid retrieval returned {len(chunks)} candidate chunks.")

    if rerank and chunks:
        chunks = rerank_chunks(query=query, chunks=chunks, top_k=top_k)
        print(f"Reranking completed. Surfaced top {len(chunks)} chunks.")
        for i, c in enumerate(chunks, 1):
            initial_info = f" | Initial RRF: {c['initial_score']:.4f}" if "initial_score" in c and c["initial_score"] is not None else ""
            print(f"  [{i}] Rerank Score: {c['score']:.4f}{initial_info} | Source: {c.get('source')}")
    else:
        chunks = chunks[:top_k]

    before_count = len(chunks)
    chunks = filter_context_chunks(
        chunks,
        max_context_tokens=max_context_tokens,
        min_rerank_score=min_rerank_score,
        dedup_threshold=dedup_threshold,
    )
    if len(chunks) < before_count:
        print(f"Context filter trimmed chunks from {before_count} to {len(chunks)} (max_context_tokens={max_context_tokens}).")

    return chunks