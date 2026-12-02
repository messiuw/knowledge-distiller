# knowledge-distiller

Turns a YouTube video into a compact, readable record of its most important content. See `GLOSSARY.md` for the vocabulary and `docs/adr/` for design decisions.

Currently implemented: `distill <url>` writes the Transcript of a Video to iCloud Drive, using the Video's manual captions in its original language. Videos without such captions fail with a clear message.

## Install

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv tool install .
# upgrade yt-dlp independently when YouTube changes break downloads:
uv tool upgrade knowledge-distiller
```

## Usage

```sh
distill <url> [<url> ...]
```

Each URL gets one result line (`created`, `skipped` or `failed` with reason); the exit code is non-zero if any Video failed. Transcript files go to
`~/Library/Mobile Documents/com~apple~CloudDocs/Knowledge Distiller/Transcripts` as `<YYYY-MM-DD> <title> [<video-id>].md`.

## Development

```sh
uv sync
uv run ruff check && uv run ruff format --check
uv run pytest
```
