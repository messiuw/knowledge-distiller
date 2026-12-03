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

# Creates the new note first, then deletes the folder's other notes that mention the Video's
# Transcript file name, so a failure never leaves the Video without a Digest. The `whose` filter
# ignores case but Video IDs are case-sensitive, so candidates are re-checked considering case.
_REPLACE_NOTE = """\
on run argv
    set folderName to item 1 of argv
    set noteBody to item 2 of argv
    set marker to "[" & (item 3 of argv) & "].md"
    tell application "Notes"
        set icloud to account "iCloud"
        if not (exists folder folderName of icloud) then
            make new folder at icloud with properties {name:folderName}
        end if
        set targetFolder to folder folderName of icloud
        set candidates to every note of targetFolder whose body contains marker
        set oldNotes to {}
        repeat with candidate in candidates
            considering case
                if (body of candidate) contains marker then
                    set end of oldNotes to contents of candidate
                end if
            end considering
        end repeat
        make new note at targetFolder with properties {body:noteBody}
        repeat with oldNote in oldNotes
            delete oldNote
        end repeat
    end tell
end run
"""


class AppleNotesDigestStore:
    def __init__(self, folder_name: str) -> None:
        self._folder_name = folder_name

    def create(self, digest: Digest) -> None:
        self._run_script(_CREATE_NOTE, self._folder_name, digest.html)

    def replace(self, digest: Digest) -> None:
        self._run_script(_REPLACE_NOTE, self._folder_name, digest.html, digest.video_id)

    def _run_script(self, script: str, *arguments: str) -> None:
        try:
            completed = subprocess.run(
                ["osascript", "-", *arguments],
                input=script,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DigestStoreError(f"could not run osascript: {error}") from error
        if completed.returncode != 0:
            raise DigestStoreError(completed.stderr.strip() or "osascript failed")
