"""Upfront check that the external tools `distill` shells out to are installed."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class RequiredTool:
    name: str
    install_command: str


_REQUIRED_TOOLS = [
    RequiredTool("ffmpeg", "brew install ffmpeg"),
    RequiredTool("whisper-cli", "brew install whisper-cpp"),
    RequiredTool("claude", "curl -fsSL https://claude.ai/install.sh | bash"),
]


def find_missing_tools(which: Callable[[str], str | None]) -> list[RequiredTool]:
    """The required tools `which` cannot find, e.g. `shutil.which`."""
    return [tool for tool in _REQUIRED_TOOLS if which(tool.name) is None]
