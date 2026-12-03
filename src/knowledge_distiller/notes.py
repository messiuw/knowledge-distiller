"""DigestStore backed by Apple Notes via AppleScript (ADR-0002)."""

import subprocess

from knowledge_distiller.pipeline import Digest, DigestStoreError

# Generous, so the first-run macOS automation prompt for Notes can be answered.
TIMEOUT_SECONDS = 600

# Values are passed as arguments, never interpolated into the script.
_CREATE_NOTE = """\
on run argv
    set folderName to item 1 of argv
    set noteBody to item 2 of argv
    tell application "Notes"
        set icloud to account "iCloud"
        if not (exists folder folderName of icloud) then
            make new folder at icloud with properties {name:folderName}
        end if
        make new note at folder folderName of icloud with properties {body:noteBody}
    end tell
end run
"""


class AppleNotesDigestStore:
    def __init__(self, folder_name: str) -> None:
        self._folder_name = folder_name

    def create(self, digest: Digest) -> None:
        try:
            completed = subprocess.run(
                ["osascript", "-", self._folder_name, digest.html],
                input=_CREATE_NOTE,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DigestStoreError(f"could not run osascript: {error}") from error
        if completed.returncode != 0:
            raise DigestStoreError(completed.stderr.strip() or "osascript failed")
