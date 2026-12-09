import os
from pathlib import Path

DATA = Path(os.environ.get("NEUROLEX_DATA", "data"))
RAW = DATA / "raw"
CLEAN = DATA / "clean"
CHROMA = DATA / "chroma"
VECTORS = DATA / "vectors.npy"
CHUNKS = DATA / "chunks.json"

MAX_PDF_PAGES = 300

EMBED_MODEL = os.environ.get("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
STRATEGIE = "paragraphes"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_CHUNK = 40

COLLECTION = "neurolex"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
LLM = os.environ.get("LLM", "mistral")
MIN_SCORE = 0.3

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
