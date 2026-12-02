"""Coarse progress reporting for long-running steps."""

import re
from collections.abc import Callable

_WHISPER_PROGRESS = re.compile(r"progress\s*=\s*(\d+)%")


class CoarsePercent:
    """Turns a stream of fine-grained percentages into a few reports: `report`
    is called with 10, 20, ... each time a new step is first reached."""

    def __init__(self, report: Callable[[int], None], step: int = 10) -> None:
        self._report = report
        self._step = step
        self._last = 0

    def update(self, percent: float) -> None:
        reached = int(percent) // self._step * self._step
        if reached > self._last:
            self._last = min(reached, 100)
            self._report(self._last)


def parse_whisper_progress(line: str) -> int | None:
    """The percentage of a `whisper-cli -pp` line such as
    `whisper_print_progress_callback: progress =  45%`, else None."""
    match = _WHISPER_PROGRESS.search(line)
    return int(match.group(1)) if match else None
