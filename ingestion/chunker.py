import json
import logging
from pathlib import Path
from typing import Optional

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.chunk_expander import PageChunkExpander
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import (
    MarkdownParams,
    MarkdownPictureSerializer,
    MarkdownTableSerializer,
)
from docling_core.types.doc import DoclingDocument
from transformers import AutoTokenizer

from config import (
    BASE_DIR,
    CHUNKED_DOCS_DIR as CHUNKS_DIR,
    EMBED_MODEL_NAME as EMBED_MODEL_ID,
)

MAX_TOKENS = 256

log = logging.getLogger(__name__)

# Lazily initialized chunker components to avoid reloading tokenizer on every request
_tokenizer = None
_chunker = None
_serializer_provider = None
_page_expander = None


class AdvancedChunkingSerializerProvider(ChunkingSerializerProvider):
    """
    Custom serializer provider configuring:
    - Table serialization: MarkdownTableSerializer for structured Markdown tables with headers.
    - Picture serialization: MarkdownPictureSerializer with traverse_pictures=True to include
      nested text, captions, and OCR annotations from pictures/diagrams.
    """

    def get_serializer(self, doc: DoclingDocument) -> ChunkingDocSerializer:
        return ChunkingDocSerializer(
            doc=doc,
            table_serializer=MarkdownTableSerializer(),
            picture_serializer=MarkdownPictureSerializer(),
            params=MarkdownParams(
                traverse_pictures=True,
            ),
        )


def get_serializer_provider() -> AdvancedChunkingSerializerProvider:
    global _serializer_provider
    if _serializer_provider is None:
        _serializer_provider = AdvancedChunkingSerializerProvider()
    return _serializer_provider


def get_chunker() -> HybridChunker:
    """
    Returns a singleton HybridChunker configured with:
    - HuggingFaceTokenizer (BAAI/bge-base-en-v1.5)
    - Custom AdvancedChunkingSerializerProvider (Table & Picture serialization)
    - Peer merging enabled
    """
    global _tokenizer, _chunker
    if _chunker is None:
        _tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID),
            max_tokens=MAX_TOKENS,
        )
        provider = get_serializer_provider()
        _chunker = HybridChunker(
            tokenizer=_tokenizer,
            serializer_provider=provider,
            repeat_table_header=True,
            merge_peers=True,
        )
    return _chunker


def get_page_expander() -> PageChunkExpander:
    """Returns a singleton PageChunkExpander."""
    global _page_expander
    if _page_expander is None:
        _page_expander = PageChunkExpander()
    return _page_expander


def chunk_docling_document(
    doc: DoclingDocument,
    document_id: str,
    source_document: str,
) -> list[dict]:
    """
    Chunks an in-memory DoclingDocument and returns chunk records
    ready for embedding and storage in Qdrant.
    """
    chunker = get_chunker()
    chunks = list(chunker.chunk(dl_doc=doc))

    expander = get_page_expander()
    serializer = chunker.serializer_provider.get_serializer(doc=doc)

    page_cache: dict[tuple[int, ...], str] = {}
    records = []

    for i, chunk in enumerate(chunks):
        page_nos = sorted(
            list(
                {
                    prov.page_no
                    for item in chunk.meta.doc_items
                    for prov in getattr(item, "prov", [])
                }
            )
        )
        page_key = tuple(page_nos)

        if page_key in page_cache:
            expanded_text = page_cache[page_key]
        else:
            try:
                expanded_chunk = expander.expand(chunk=chunk, dl_doc=doc, serializer=serializer)
                expanded_text = expanded_chunk.text
            except Exception as e:
                log.debug("Page expansion fallback for chunk %d: %s", i, e)
                expanded_text = chunk.text
            if page_key:
                page_cache[page_key] = expanded_text

        contextualized_text = chunker.contextualize(chunk=chunk)

        records.append(
            {
                "chunk_index": i,
                "text": contextualized_text,
                "source_document": source_document,
                "document_id": document_id,
                "page_numbers": page_nos,
                "page_expanded_text": expanded_text,
            }
        )

    return records


def chunk_document(doc_path: Path) -> tuple[Path, list[dict]]:
    """
    Chunks a parsed Docling JSON document and saves chunks to db/chunked_docs/<doc_stem>/chunks.json.

    Features (Stage 2 — Advanced chunking):
    1. Load parsed JSON into DoclingDocument
    2. Picture serialization (MarkdownPictureSerializer with traverse_pictures=True)
    3. Table serialization (MarkdownTableSerializer)
    4. HybridChunker with HuggingFaceTokenizer & peer merging
    5. Page expansion (PageChunkExpander to capture full-page context)
    6. Contextualization (chunker.contextualize to inject document hierarchy/headings)

    Returns:
        tuple[Path, list[dict]]: (chunks_file_path, records)
    """
    doc_path = Path(doc_path)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = CHUNKS_DIR / doc_path.stem
    chunks_file = output_dir / "chunks.json"

    # If chunks already exist, load and return them
    if chunks_file.is_file():
        try:
            with chunks_file.open("r", encoding="utf-8") as f:
                records = json.load(f)
            log.info("Chunks already exist for %s: %d chunks loaded.", doc_path.name, len(records))
            return chunks_file, records
        except Exception:
            pass

    # 1. Load parsed JSON
    doc = DoclingDocument.load_from_json(doc_path)

    # 2. HybridChunker with custom Table & Picture serialization
    chunker = get_chunker()
    chunks = list(chunker.chunk(dl_doc=doc))

    # 3. Setup Page Expansion & Serializer
    expander = get_page_expander()
    serializer = chunker.serializer_provider.get_serializer(doc=doc)

    # Cache page-expanded text by page set to avoid redundant page re-serializations
    page_cache: dict[tuple[int, ...], str] = {}

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for i, chunk in enumerate(chunks):
        # Extract page numbers from item provenance
        page_nos = sorted(
            list(
                {
                    prov.page_no
                    for item in chunk.meta.doc_items
                    for prov in getattr(item, "prov", [])
                }
            )
        )
        page_key = tuple(page_nos)

        # 4. Page expansion: expand chunk to containing page content
        if page_key in page_cache:
            expanded_text = page_cache[page_key]
        else:
            try:
                expanded_chunk = expander.expand(chunk=chunk, dl_doc=doc, serializer=serializer)
                expanded_text = expanded_chunk.text
            except Exception as e:
                log.debug("Page expansion fallback for chunk %d: %s", i, e)
                expanded_text = chunk.text
            if page_key:
                page_cache[page_key] = expanded_text

        # 5. Contextualization: structure-aware serialized text (headings, hierarchy)
        contextualized_text = chunker.contextualize(chunk=chunk)

        records.append(
            {
                "chunk_index": i,
                "text": contextualized_text,
                "source_document": doc_path.name,
                "document_id": doc_path.stem,
                "page_numbers": page_nos,
                "page_expanded_text": expanded_text,
            }
        )

    with chunks_file.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    log.info("Saved %d chunks to %s", len(records), chunks_file)
    return chunks_file, records


def main():
    parsed_dir = BASE_DIR / "db" / "parsed_docs"
    parsed_files = [p for p in parsed_dir.glob("*.json") if "manifest" not in p.name]

    if parsed_files:
        sample_doc = parsed_files[0]
        log.info("Running advanced chunking on sample doc: %s", sample_doc.name)
        chunks_file, records = chunk_document(sample_doc)
        print(f"Processed {len(records)} chunks -> {chunks_file}")
    else:
        print(f"No parsed docs found in {parsed_dir}")


if __name__ == "__main__":
    main()
