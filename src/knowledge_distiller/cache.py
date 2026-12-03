"""Location of the local cache shared by the Whisper model and the Transcript cache."""

from pathlib import Path

CACHE_DIR = Path.home() / "Library" / "Caches" / "knowledge-distiller"
TRANSCRIPT_CACHE_DIR = CACHE_DIR / "transcripts"
