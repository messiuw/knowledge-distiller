"""Small file helpers shared by the pipeline and the Transcript cache."""

import os
from pathlib import Path


def write_atomically(path: Path, text: str) -> None:
    """Write via a temporary file so no half-written file is left."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
