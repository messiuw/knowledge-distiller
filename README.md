# knowledge-distiller

Turns a YouTube video into a compact, readable record of its most important content. See `GLOSSARY.md` for the vocabulary and `docs/adr/` for design decisions.

Currently implemented: `distill <url>` takes the Video's manual captions in its original language as the Transcript (without them, or with `--transcribe`, the audio is transcribed locally with whisper.cpp, model `large-v3-turbo`, language auto-detected), has `claude -p` write a German Summary and 5 to 10 Key Points (each linked to its moment in the Video), stores that Digest in Apple Notes (iCloud account, folder "Knowledge Distiller", created if missing) and then writes the Transcript to iCloud Drive. If the Notes write fails, no Transcript file is written; if the Transcript write fails after the Digest, running the Video again replaces that Digest.

Requires macOS (Apple Notes via `osascript`), the `claude` CLI, logged in with your Claude subscription, and Homebrew packages for transcription:

```sh
brew install whisper-cpp ffmpeg
```

The Whisper model (`ggml-large-v3-turbo.bin`, about 1.6 GB) is downloaded on first use into `~/Library/Caches/knowledge-distiller/`.

## Install

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv tool install .
# upgrade yt-dlp independently when YouTube changes break downloads:
uv tool upgrade knowledge-distiller
```

## Usage

```sh
distill [--transcribe] <url> [<url> ...]
```

`--transcribe` always uses Whisper, even if manual captions exist. Whisper is also used when the Video's original language cannot be determined, or when its manual captions are empty or unreadable; progress lines on stderr say why. The Transcript header states the source (`captions` or `Whisper`) and the language (detected by Whisper in the latter case). The downloaded audio lives in a temporary directory and is deleted after transcription.

Each URL gets one result line (`created`, `skipped` or `failed` with reason); the exit code is non-zero if any Video failed. Transcript files go to
`~/Library/Mobile Documents/com~apple~CloudDocs/Knowledge Distiller/Transcripts` as `<YYYY-MM-DD> <title> [<video-id>].md`.

## Development

```sh
uv sync
uv run ruff check && uv run ruff format --check
uv run pytest
```
