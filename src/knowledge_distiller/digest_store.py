"""DigestStore adapter: narrow interface plus the Apple Notes implementation."""

import html
import subprocess
from typing import Protocol

from knowledge_distiller.digest import video_marker


class DigestStoreError(Exception):
    """The Digest could not be read from or written to the store."""


class DigestStore(Protocol):
    def exists(self, video_id: str) -> bool:
        """Whether a Digest for the Video exists. Raises DigestStoreError."""
        ...

    def create(self, video_id: str, title: str, body_html: str) -> None:
        """Store a new Digest. Raises DigestStoreError; nothing is left
        half-written."""
        ...

    def replace(self, video_id: str, title: str, body_html: str) -> None:
        """Replace the existing Digest of the Video (create it if missing).
        Raises DigestStoreError."""
        ...


# All data reaches the script via argv, never via string interpolation.
# argv: action, folder name, marker, title, body HTML. The marker is the Video
# link of the Digest. `whose` narrows the notes inside Notes; the case-sensitive
# re-check guards against its case-insensitive matching.
_APPLESCRIPT = """
on run argv
    set theAction to item 1 of argv
    set folderName to item 2 of argv
    set marker to item 3 of argv
    set noteTitle to item 4 of argv
    set noteBody to item 5 of argv
    tell application "Notes"
        tell account "iCloud"
            if not (exists folder folderName) then
                make new folder with properties {name:folderName}
            end if
            set theFolder to folder folderName
            if theAction is not "create" then
                set candidates to (notes of theFolder whose body contains marker)
                set matches to {}
                considering case
                    repeat with candidate in candidates
                        set theNote to contents of candidate
                        if (body of theNote) contains marker then
                            set end of matches to theNote
                        end if
                    end repeat
                end considering
                if theAction is "exists" then
                    if (count of matches) > 0 then return "yes"
                    return "no"
                end if
            end if
            make new note at theFolder with properties {name:noteTitle, body:noteBody}
            if theAction is "replace" then
                repeat with oldNote in matches
                    delete (contents of oldNote)
                end repeat
            end if
        end tell
    end tell
    return "ok"
end run
"""

_TIMEOUT_SECONDS = 120
_ACTION_LABELS = {"exists": "lookup", "create": "write", "replace": "replace"}


class AppleNotesDigestStore:
    """DigestStore backed by Apple Notes (iCloud account) via `osascript`.

    Not unit tested; verified manually. A Digest is found by its Video link
    (`video_marker`), which every Digest body contains. `replace` creates the
    new note before deleting the old ones, so a failure never loses a Digest.
    """

    def __init__(self, folder_name: str, executable: str = "osascript") -> None:
        self._folder_name = folder_name
        self._executable = executable

    def exists(self, video_id: str) -> bool:
        return self._run("exists", video_id, "", "") == "yes"

    def create(self, video_id: str, title: str, body_html: str) -> None:
        self._run("create", video_id, title, _note_body(title, body_html))

    def replace(self, video_id: str, title: str, body_html: str) -> None:
        self._run("replace", video_id, title, _note_body(title, body_html))

    def _run(self, action: str, video_id: str, title: str, body: str) -> str:
        command = [
            self._executable,
            "-e",
            _APPLESCRIPT,
            action,
            self._folder_name,
            video_marker(video_id),
            title,
            body,
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=_TIMEOUT_SECONDS,
            )
        except FileNotFoundError as error:
            raise DigestStoreError(
                f"`{self._executable}` not found; Apple Notes needs macOS"
            ) from error
        except subprocess.TimeoutExpired as error:
            raise DigestStoreError(
                f"Apple Notes did not respond within {_TIMEOUT_SECONDS} seconds"
            ) from error
        except OSError as error:
            raise DigestStoreError(
                f"could not run `{self._executable}`: {error}"
            ) from error
        if completed.returncode != 0:
            stderr = completed.stderr.strip()
            message = f"Apple Notes {_ACTION_LABELS[action]} failed: {stderr}"
            if "-1743" in stderr:
                message += (
                    " (Automation permission missing: allow this terminal to "
                    "control Notes in System Settings > Privacy & Security > "
                    "Automation)"
                )
            raise DigestStoreError(message)
        return completed.stdout.strip()


def _note_body(title: str, body_html: str) -> str:
    # Notes derives the note title from the first line of the body.
    return f"<h1>{html.escape(title)}</h1>\n{body_html}"
