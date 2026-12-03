import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from config import (
    BATCH_SIZE,
    CHUNKED_DOCS_DIR as CHUNKS_DIR,
    EMBED_MODEL_NAME as MODEL_NAME,
    QDRANT_COLLECTION as COLLECTION_NAME,
    QDRANT_URL,
)

log = logging.getLogger(__name__)

_model = None
_client = None


def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_qdrant_client():
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)
    return _client


def ensure_collection():
    client = get_qdrant_client()
    model = get_embedding_model()

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=model.get_sentence_embedding_dimension(),
                distance=models.Distance.COSINE,
            ),
        )
        log.info("Created collection: %s", COLLECTION_NAME)


    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="text",
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WORD,
            lowercase=True,
            scoring=True,
        ),
        wait=True,
    )

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="document_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
        wait=True,
    )

    log.info("BM25 text index and document_id index ensured.")


def document_exists_in_qdrant(document_id: str) -> bool:
    """Check whether any chunks with the given document_id already exist in Qdrant."""
    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        return False

    result = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        ),
        exact=True,
    )
    return result.count > 0


def embed_and_store_chunks(records: list[dict]) -> int:
    """
    Takes a list of chunk dicts containing:
    text, source_document, document_id, chunk_index.

    Checks for duplicate chunks, embeds new chunks,
    and upserts them into Qdrant.

    Returns the number of newly stored chunks.
    """
    if not records:
        return 0

    ensure_collection()

    client = get_qdrant_client()
    model = get_embedding_model()

    # Retrieve existing chunk hashes from Qdrant.
    existing_hashes = set()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            offset=offset,
            with_payload=["chunk_hash"],
            with_vectors=False,
        )

        for point in points:
            if point.payload and point.payload.get("chunk_hash"):
                existing_hashes.add(point.payload["chunk_hash"])

        if offset is None:
            break

    # Identify new chunks.
    new_chunks = {}

    uploaded_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for record in records:
        text = record.get("text", "").strip()

        if not text:
            continue

        chunk_hash = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        if chunk_hash in existing_hashes or chunk_hash in new_chunks:
            continue

        new_chunks[chunk_hash] = {
            "text": text,
            "source_document": record.get("source_document", "unknown"),
            "document_id": record.get("document_id", "unknown"),
            "chunk_index": record.get("chunk_index"),
            "page_numbers": record.get("page_numbers", []),
            "uploaded_at": record.get("uploaded_at", uploaded_at),
        }

    if not new_chunks:
        log.info("No new chunks to embed.")
        return 0

    items = list(new_chunks.items())

    # Batch embedding and upserting.
    for start in range(0, len(items), BATCH_SIZE):

        batch = items[start:start + BATCH_SIZE]

        texts = [
            rec["text"] for _, rec in batch
        ]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        points = [
            models.PointStruct(
                id=str(
                    uuid.uuid5(uuid.NAMESPACE_URL, chunk_hash)
                ),
                vector=embedding.tolist(),
                payload={
                    "chunk_hash": chunk_hash,
                    **rec,
                },
            )
            for (chunk_hash, rec), embedding
            in zip(batch, embeddings)
        ]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

        log.info(
            "Stored %d/%d chunks in Qdrant",
            min(start + len(batch), len(items)),
            len(items),
        )

    return len(items)


def main():
    ensure_collection()

    all_records = []

    for file_path in CHUNKS_DIR.glob("*/chunks.json"):
        with file_path.open("r", encoding="utf-8") as file:
            all_records.extend(json.load(file))

    added = embed_and_store_chunks(all_records)

    print(
        f"Finished embedding scan. Added {added} new chunks."
    )


if __name__ == "__main__":
    main()
