"""Where the tool keeps its cached data: one root, derived once."""

from pathlib import Path

CACHE_ROOT = Path.home() / "Library/Caches/knowledge-distiller"
TRANSCRIPT_CACHE_DIR = CACHE_ROOT / "transcripts"
WHISPER_MODEL_DIR = CACHE_ROOT / "whisper"
