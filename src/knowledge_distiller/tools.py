"""Check that the external tools the pipeline shells out to are installed."""

import shutil
from collections.abc import Callable

# Executable name -> command that installs it.
REQUIRED_TOOLS = {
    "ffmpeg": "brew install ffmpeg",
    "whisper-cli": "brew install whisper-cpp",
    "claude": "curl -fsSL https://claude.ai/install.sh | bash",
}


def missing_tool_messages(
    which: Callable[[str], str | None] = shutil.which,
) -> list[str]:
    """One message per required tool that is not on PATH, naming its install
    command."""
    return [
        f"{tool} not found; install it with: {command}"
        for tool, command in REQUIRED_TOOLS.items()
        if which(tool) is None
    ]
