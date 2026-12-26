"""Project settings, read from the environment and an optional .env file.

Real environment variables win over values in .env. Relative paths are resolved
against the project folder, so the app behaves the same from any directory.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _text(name, default):
    return os.getenv(name, "").strip() or default


def _positive_int(name, default):
    raw = _text(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise SystemExit(f"{name} must be a positive whole number, got {raw!r}.")
    return value


def _path(name, default):
    return BASE_DIR / _text(name, default)


OLLAMA_MODEL = _text("OLLAMA_MODEL", "llama3")
# Optional: a different model for judging and scoring. Empty means "same as the debaters".
OLLAMA_JUDGE_MODEL = _text("OLLAMA_JUDGE_MODEL", "")
OLLAMA_VISION_MODEL = _text("OLLAMA_VISION_MODEL", "moondream")
OLLAMA_BASE_URL = _text("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_URL = _text("OLLAMA_URL", f"{OLLAMA_BASE_URL}/api/generate")
# Generous by default: the first call also has to load the model from disk.
OLLAMA_REQUEST_TIMEOUT = _positive_int("OLLAMA_REQUEST_TIMEOUT", 180)

MIN_ROUNDS, MAX_ROUNDS = 1, 5
DEBATE_ROUNDS = _positive_int("DEBATE_ROUNDS", 3)
if DEBATE_ROUNDS > MAX_ROUNDS:
    raise SystemExit(f"DEBATE_ROUNDS must be between {MIN_ROUNDS} and {MAX_ROUNDS}.")

RETRIEVAL_MODE = _text("RETRIEVAL_MODE", "keyword").lower()
if RETRIEVAL_MODE not in {"keyword", "embedding"}:
    raise SystemExit("RETRIEVAL_MODE must be 'keyword' or 'embedding'.")

DOCS_DIR = _path("DOCS_DIR", "docs")
LOG_DIR = _path("LOG_DIR", "logs")
WEB_PORT = _positive_int("WEB_PORT", 5000)
