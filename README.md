# knowledge-distiller

`distill` turns a YouTube Video into a Digest in Apple Notes (see `GLOSSARY.md`).

It runs on macOS only: it writes to Apple Notes and iCloud Drive and transcribes locally with whisper.cpp (see `docs/adr/0001-mac-only-local-processing.md`).

## Install

```bash
uv tool install .
```

## Usage

```bash
distill https://www.youtube.com/watch?v=<id>
```

Without manual captions in the Video's original language (or with `--transcribe`), the audio is transcribed locally with whisper.cpp; the `large-v3-turbo` model is downloaded on first use into `~/Library/Caches/knowledge-distiller/`.

The Digest (German Summary and Key Points, produced via `claude -p`) is written to the "Knowledge Distiller" folder of the iCloud account in Apple Notes; the Transcript goes to `Knowledge Distiller/Transcripts` in iCloud Drive.

A Video that was already distilled (a Transcript file with its video ID exists) is skipped. With `--force` it is distilled again and its Digest and Transcript file are replaced.

Several URLs can be passed in one call (`distill <url> <url> ...`); each Video gets a `created`, `skipped` or `failed` line, a failing Video does not stop the others, and the exit code is 1 if any Video failed. A finished Transcript is cached in `~/Library/Caches/knowledge-distiller/transcripts/` until its Digest and Transcript file are written, so a retry after a failure does not fetch or transcribe it again. A leftover cached Transcript is reused even with `--force`; delete it from that folder to start fresh.

## Requirements

`distill` checks upfront that these tools are on the `PATH` and names the install command of each missing one:

| Tool | Install |
| --- | --- |
| `ffmpeg` | `brew install ffmpeg` |
| `whisper-cli` | `brew install whisper-cpp` |
| `claude` | `curl -fsSL https://claude.ai/install.sh \| bash` |

Progress for each step (download, transcription, summarization) is printed to stderr. A Video longer than three hours triggers a warning but is processed normally.

## Configuration

Optional. Without a config file the defaults below apply. Create `~/.config/knowledge-distiller/config.toml` to override any of them; all keys are optional, and unknown keys or invalid values abort `distill` before anything is processed.

```toml
# Name of the folder in the iCloud account of Apple Notes
notes_folder = "Knowledge Distiller"

# Folder for Transcript files (~ is expanded)
transcript_folder = "~/Library/Mobile Documents/com~apple~CloudDocs/Knowledge Distiller/Transcripts"

# whisper.cpp model, downloaded on first use
whisper_model = "large-v3-turbo"

# Timeout for writing a Digest to Apple Notes; generous so the first-run macOS automation prompt can be answered
notes_timeout_seconds = 600

# Bounds for the number of Key Points per Digest (1 <= min <= max)
min_key_points = 5
max_key_points = 10
```

## Troubleshooting

### `zsh: no matches found: https://www.youtube.com/watch?v=…`

zsh treats the `?` in the URL as a filename wildcard and aborts before `distill` even starts. Put the URL in quotes:

```bash
distill "https://www.youtube.com/watch?v=<id>"
```

Links copied from YouTube often carry `?si=…` or `&t=…`, so quoting is the safe habit. To paste URLs without quotes, turn off wildcard expansion for `distill` only by adding this line to `~/.zshrc` (then open a new terminal or run `source ~/.zshrc`):

```bash
alias distill='noglob distill'
```

## Uninstall

Uninstall by package name (not by the command name `distill`):

```bash
uv tool uninstall knowledge-distiller
```

`uv tool list` shows which tools are installed through uv.

This only removes the command. The following stay in place and can be removed by hand if wanted:

- Cache with the Whisper model (about 1.6 GB) and the Transcript cache: `rm -rf ~/Library/Caches/knowledge-distiller`
- Config file, if one was created: `rm -rf ~/.config/knowledge-distiller`
- Digests in the "Knowledge Distiller" folder in Apple Notes and Transcript files in `iCloud Drive/Knowledge Distiller/Transcripts`; these are the results and are not touched by uninstalling
- Homebrew packages, if nothing else needs them: `brew uninstall whisper-cpp ffmpeg`

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy
```

## Disclaimer

`distill` downloads Video audio and captions via `yt-dlp`. You are responsible for making sure your use complies with YouTube's Terms of Service and the rights of the content owners.

## License

MIT, see `LICENSE`.
