import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from docling.backend.docling_parse_backend import (
    ThreadedDoclingParseDocumentBackend,
)
from docling.datamodel.base_models import (
    ConversionStatus,
    InputFormat,
)
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    PictureDescriptionApiOptions,
)
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from sop_qa_rag/.env
load_dotenv(BASE_DIR / ".env")

RAW_DIR = BASE_DIR / "db" / "raw_docs"
OUTPUT_DIR = BASE_DIR / "db" / "parsed_docs"

# Align with delete_pdf_vec.py (db/parsed_docs/parsed_manifest.json)
MANIFEST_PATH = OUTPUT_DIR / "parsed_manifest.json"
ALT_MANIFEST_PATH = BASE_DIR / "db" / "manifest.json"

RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)
# Keep log alias for backward compatibility
log = logger


# ============================================================
# 3. GROQ CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")
GROQ_MODEL = os.getenv(
    "GROQ_VISION_MODEL",
    os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
)


# ============================================================
# 4. HASH GENERATION
# ============================================================

def calculate_file_hash(file_path: Path) -> str:
    """
    Generate SHA256 hash for a PDF.

    Reading in chunks avoids loading the entire PDF into memory.
    """
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while chunk := file.read(1024 * 1024):
            sha256.update(chunk)

    return sha256.hexdigest()


# Alias for backward compatibility with app.py and other callers
calculate_hash = calculate_file_hash


# ============================================================
# 5. MANIFEST MANAGEMENT
# ============================================================

def load_manifest() -> dict:
    """
    Load previously processed document hashes.

    Manifest format:
    {
        "sha256_hash": "sha256_hash.json"
    }
    """
    manifest = {}

    # Primary manifest path (db/parsed_docs/parsed_manifest.json)
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
                loaded = json.load(file)
            if isinstance(loaded, dict):
                manifest = loaded
            else:
                logger.warning("Invalid manifest format in %s.", MANIFEST_PATH)
        except (json.JSONDecodeError, OSError) as error:
            logger.warning("Could not load manifest from %s: %s", MANIFEST_PATH, error)

    # Fallback to secondary/legacy manifest (db/manifest.json) if primary is empty
    if not manifest and ALT_MANIFEST_PATH.exists() and ALT_MANIFEST_PATH != MANIFEST_PATH:
        try:
            with open(ALT_MANIFEST_PATH, "r", encoding="utf-8") as file:
                loaded = json.load(file)
            if isinstance(loaded, dict):
                manifest = loaded
        except (json.JSONDecodeError, OSError):
            pass

    return manifest


def _atomic_write_json(target_path: Path, data: dict) -> None:
    """Write JSON data atomically to target_path with retry on Windows file locks."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
        file.write("\n")

    for attempt in range(5):
        try:
            temp_path.replace(target_path)
            return
        except PermissionError:
            if attempt == 4:
                # Direct copy fallback if atomic replace is locked
                shutil.copyfile(temp_path, target_path)
                temp_path.unlink(missing_ok=True)
                return
            time.sleep(0.1)


def save_manifest(manifest: dict) -> None:
    """
    Save manifest atomically to avoid corrupting it
    if the program stops during writing.
    """
    _atomic_write_json(MANIFEST_PATH, manifest)

    # Sync secondary manifest if it already exists to maintain consistency
    if ALT_MANIFEST_PATH != MANIFEST_PATH and ALT_MANIFEST_PATH.exists():
        try:
            _atomic_write_json(ALT_MANIFEST_PATH, manifest)
        except Exception as error:
            logger.debug("Could not sync alt manifest %s: %s", ALT_MANIFEST_PATH, error)


# ============================================================
# 6. DOCLING PIPELINE CONFIGURATION
# ============================================================

def create_converter() -> DocumentConverter:
    """
    Configure the standard Docling PDF pipeline.

    Features:
    - OCR
    - Table structure extraction
    - Page image generation
    - Picture-region detection
    - Groq VLM picture descriptions (enabled when GROQ_API_KEY is available)
    """
    pipeline_options = PdfPipelineOptions()

    # ---------------- OCR ----------------
    pipeline_options.do_ocr = True

    # ---------------- TABLE EXTRACTION ----------------
    pipeline_options.do_table_structure = True

    # ---------------- PAGE IMAGES ----------------
    pipeline_options.generate_page_images = True

    # ---------------- PICTURE DESCRIPTION ----------------
    if GROQ_API_KEY:
        pipeline_options.do_picture_description = True
        # Permit Docling to send detected picture images to Groq.
        pipeline_options.enable_remote_services = True

        pipeline_options.picture_description_options = (
            PictureDescriptionApiOptions(
                url=GROQ_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                params={
                    "model": GROQ_MODEL,
                    "temperature": 0.2,
                    "max_tokens": 1024,
                },
                prompt=(
                    "You are analyzing a technical electronics document. "
                    "Describe the visual content accurately and systematically. "
                    "Identify visible electronic components, circuit symbols, "
                    "connections, component identifiers, labels, values, "
                    "pin names, and circuit topology. "
                    "Explain how the visible components are connected when "
                    "the connections can be determined from the image. "
                    "Preserve exact component identifiers and numerical values "
                    "whenever they are readable. "
                    "Do not guess or invent unreadable labels, values, "
                    "or connections. Explicitly mention when information "
                    "cannot be read from the image."
                ),
                scale=2.0,
                picture_area_threshold=0.01,
                concurrency=1,
                timeout=90,
            )
        )
    else:
        logger.warning(
            "GROQ_API_KEY environment variable is missing. "
            "Picture description enrichment is disabled."
        )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=ThreadedDoclingParseDocumentBackend,
            )
        }
    )

    return converter


# ============================================================
# 7. PARSE A SINGLE PDF
# ============================================================

def parse_pdf_bytes(
    pdf_bytes: bytes,
    filename: str = "document.pdf",
    converter: Optional[DocumentConverter] = None,
):
    """
    Parse PDF bytes without persisting the raw PDF or parsed JSON to disk.
    Uses a temporary directory solely for Docling conversion and cleans up immediately.
    Returns:
        tuple[DoclingDocument, str]: (doc, file_hash)
    """
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    safe_name = Path(filename).name or f"{file_hash}.pdf"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_pdf_path = Path(tmp_dir) / safe_name
        tmp_pdf_path.write_bytes(pdf_bytes)
        doc, _ = parse_pdf_in_memory(tmp_pdf_path, converter=converter)

    return doc, file_hash


def parse_pdf_in_memory(
    pdf_path: Path,
    converter: Optional[DocumentConverter] = None,
):
    """
    Parse one PDF and return (DoclingDocument, file_hash) in memory
    without saving parsed JSON files to disk.
    """
    pdf_path = Path(pdf_path)
    logger.info("Processing in memory: %s", pdf_path.name)

    file_hash = calculate_file_hash(pdf_path)

    if converter is None:
        converter = create_converter()

    result = converter.convert(pdf_path)
    status = result.status

    logger.info(
        "Conversion status for %s: %s",
        pdf_path.name,
        status,
    )

    if status not in {
        ConversionStatus.SUCCESS,
        ConversionStatus.PARTIAL_SUCCESS,
    }:
        logger.error("Conversion failed for %s", pdf_path.name)
        for error in getattr(result, "errors", []):
            logger.error("%s", error)
        raise RuntimeError(f"Conversion failed for {pdf_path.name} with status {status}")

    if result.document is None:
        logger.error("No DoclingDocument returned for %s", pdf_path.name)
        raise RuntimeError(f"No DoclingDocument returned for {pdf_path.name}")

    for error in getattr(result, "errors", []):
        logger.warning("Conversion warning for %s: %s", pdf_path.name, error)

    return result.document, file_hash


def parse_pdf(
    pdf_path: Path,
    converter: Optional[DocumentConverter] = None,
) -> tuple[Path, str, bool]:
    """
    Parse one PDF and save its DoclingDocument as JSON.

    Returns:
        tuple[Path, str, bool]: (output_json_path, file_hash, is_newly_parsed)
    """
    pdf_path = Path(pdf_path)
    logger.info("Processing: %s", pdf_path.name)

    # Generate hash.
    file_hash = calculate_file_hash(pdf_path)

    output_filename = f"{file_hash}.json"
    output_path = OUTPUT_DIR / output_filename

    manifest = load_manifest()

    # Check if already successfully parsed with valid non-empty file
    if output_path.is_file() and output_path.stat().st_size > 0:
        if file_hash not in manifest:
            manifest[file_hash] = output_filename
            save_manifest(manifest)
        logger.info("Parsed JSON already exists: %s", output_filename)
        return output_path, file_hash, False

    if converter is None:
        converter = create_converter()

    result = converter.convert(pdf_path)
    status = result.status

    logger.info(
        "Conversion status for %s: %s",
        pdf_path.name,
        status,
    )

    # Save both successful and partial results.
    if status not in {
        ConversionStatus.SUCCESS,
        ConversionStatus.PARTIAL_SUCCESS,
    }:
        logger.error(
            "Conversion failed for %s",
            pdf_path.name,
        )
        for error in getattr(result, "errors", []):
            logger.error("%s", error)
        raise RuntimeError(f"Conversion failed for {pdf_path.name} with status {status}")

    # Ensure a document is available.
    if result.document is None:
        logger.error(
            "No DoclingDocument returned for %s",
            pdf_path.name,
        )
        raise RuntimeError(f"No DoclingDocument returned for {pdf_path.name}")

    # Save structured DoclingDocument JSON.
    result.document.save_as_json(output_path)
    logger.info(
        "Saved parsed document: %s",
        output_path,
    )

    # Report conversion errors/warnings, if any.
    for error in getattr(result, "errors", []):
        logger.warning(
            "Conversion warning for %s: %s",
            pdf_path.name,
            error,
        )

    # Update manifest atomically after JSON is successfully saved
    manifest = load_manifest()
    manifest[file_hash] = output_filename
    save_manifest(manifest)

    return output_path, file_hash, True


# ============================================================
# 8. PROCESS ALL PDFs
# ============================================================

def main():
    pdf_files = sorted(
        [p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
    )

    if not pdf_files:
        logger.warning(
            "No PDF files found in: %s",
            RAW_DIR,
        )
        return

    logger.info("Found %d PDF files.", len(pdf_files))

    manifest = load_manifest()

    # Create converter once and reuse it across files
    converter = create_converter()

    processed_count = 0
    skipped_count = 0
    failed_count = 0

    for pdf_path in pdf_files:
        try:
            file_hash = calculate_file_hash(pdf_path)

            output_filename = f"{file_hash}.json"
            output_path = OUTPUT_DIR / output_filename

            # Check manifest and actual non-empty output file.
            if (
                file_hash in manifest
                and output_path.is_file()
                and output_path.stat().st_size > 0
            ):
                logger.info(
                    "Skipping already processed PDF: %s",
                    pdf_path.name,
                )
                skipped_count += 1
                continue

            # Parse document.
            output_path, _, is_newly_parsed = parse_pdf(
                pdf_path=pdf_path,
                converter=converter,
            )

            if is_newly_parsed:
                processed_count += 1
            else:
                skipped_count += 1

        except Exception:
            logger.exception(
                "Failed to process file: %s",
                pdf_path.name,
            )
            failed_count += 1

    # ========================================================
    # 9. FINAL SUMMARY
    # ========================================================

    logger.info("=" * 55)
    logger.info("PARSING COMPLETED")
    logger.info("=" * 55)

    logger.info("Total PDFs       : %d", len(pdf_files))
    logger.info("Newly processed  : %d", processed_count)
    logger.info("Skipped          : %d", skipped_count)
    logger.info("Failed           : %d", failed_count)

    logger.info("Parsed documents : %s", OUTPUT_DIR)
    logger.info("Manifest         : %s", MANIFEST_PATH)


if __name__ == "__main__":
    main()
