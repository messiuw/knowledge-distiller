# Digest in Apple Notes, Transcript in iCloud Drive

Each Digest is written to Apple Notes (iCloud account, so it syncs to all devices), while the full Transcript is written as a Markdown file to iCloud Drive. Keeping the Transcript out of the note keeps the Digest short and readable on every device, and a plain file stays reusable for re-summarizing later. The Digest references its Transcript by file name only, because `file://` links from Notes do not work on iPhone or iPad; the Video ID in the file name makes it unambiguous.

## Considered Options

- **Everything in Apple Notes**: long Transcripts bloat the note.
- **Markdown/Obsidian vault for everything**: more durable, but needs an extra app on iOS and the owner prefers Apple Notes.
- **Transcript attached to the note as well**: tappable everywhere, but stores the Transcript twice.
