# Mac-only, local processing with summarization via Claude subscription

The tool runs only as a CLI on the owner's Apple Silicon Mac. The Synology NAS (DS224+) was rejected as a host: its Celeron CPU cannot transcribe in reasonable time, and the Mac is the only machine that can write to Apple Notes. Transcription runs locally with whisper.cpp; Summary and Key Points are produced through `claude -p` using the owner's existing Claude subscription. The driver is cost, not privacy: anything that needs pay-per-use API credits is ruled out, while a service usable with an existing account is acceptable.

## Considered Options

- **Cloud transcription and summarization APIs**: fastest and NAS-friendly, but require API credits.
- **Local LLM via Ollama**: free, but a model that fits into 16 GB is noticeably weaker at German summaries of long Transcripts.
- **Share-sheet submission from iPhone with a synced queue**: dropped because Videos are almost always watched on the Mac or TV.
