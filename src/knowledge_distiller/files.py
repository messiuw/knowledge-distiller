"""Small file helpers shared by the pipeline and the Transcript cache."""

import os
import tempfile
from pathlib import Path


def write_atomically(path: Path, text: str) -> None:
    """Write via a unique temporary file in the same folder, so no half-written
    file is left and concurrent writers do not clash. The temporary name starts
    with "." and ends with ".tmp"."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".",
        suffix=".tmp",
        delete=False,
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(text)
            file.flush()
            # mkstemp files are private; give the result normal permissions.
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
        except BaseException:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # Cleanup is best effort; the original error is what matters.
                pass
            raise
