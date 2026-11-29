import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# Storage Paths
DB_DIR = Path(os.getenv("DB_DIR", str(BASE_DIR / "db")))
RAW_DOCS_DIR = DB_DIR / "raw_docs"
PARSED_DOCS_DIR = DB_DIR / "parsed_docs"
CHUNKED_DOCS_DIR = DB_DIR / "chunked_docs"
TO_DELETE_DIR = DB_DIR / "to_delete_docs"
PARSED_MANIFEST_PATH = PARSED_DOCS_DIR / "parsed_manifest.json"

# Ensure directories exist
for directory in (RAW_DOCS_DIR, PARSED_DOCS_DIR, CHUNKED_DOCS_DIR, TO_DELETE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Qdrant Vector Database
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "sop_chunks")

# Models
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))

# LLM / Groq
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")

# Server Config
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", "8000"))
