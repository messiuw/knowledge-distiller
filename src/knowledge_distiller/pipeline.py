"""The Distill pipeline: the single seam between the CLI and the adapters."""

import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from knowledge_distiller.digest import (
    InvalidSummarizerOutput,
    render_digest_html,
    validate_summarizer_output,
)
from knowledge_distiller.digest_store import DigestStore, DigestStoreError
from knowledge_distiller.files import write_atomically
from knowledge_distiller.models import (
    CaptionTrack,
    ResultStatus,
    Segment,
    TranscriptSource,
    VideoMetadata,
    VideoResult,
)
from knowledge_distiller.summarizer import Summarizer, SummarizerError
from knowledge_distiller.transcriber import Transcriber, TranscriberError
from knowledge_distiller.transcript import render_transcript, transcript_file_name
from knowledge_distiller.transcript_cache import (
    CachedTranscript,
    TranscriptCache,
    TranscriptCacheError,
)
from knowledge_distiller.urls import InvalidVideoUrl, extract_video_id
from knowledge_distiller.video_source import VideoSource, VideoSourceError


@dataclass(frozen=True)
class Options:
    """Behavior switches of a run. Later tickets add fields here."""

    # Use Whisper even if suitable captions exist.
    transcribe: bool = False
    # Regenerate Videos that are already distilled instead of skipping them.
    force: bool = False


@dataclass(frozen=True)
class Adapters:
    """The injected adapters. Later tickets add fields here."""

    video_source: VideoSource
    summarizer: Summarizer
    digest_store: DigestStore
    transcriber: Transcriber


def distill(
    urls: Sequence[str],
    options: Options,
    adapters: Adapters,
    *,
    transcript_dir: Path,
    cache_dir: Path,
    today: date | None = None,
    on_result: Callable[[VideoResult], None] | None = None,
    on_progress: Callable[[str, str], None] | None = None,
) -> list[VideoResult]:
    """Distill each URL and return one result per URL, in input order.

    A failure for one Video never aborts the others. `on_result` is called
    with each result as soon as it is known; `on_progress` with the URL and a
    short description of the step that is starting.

    `cache_dir` holds finished Transcripts of Videos that are not yet fully
    distilled, so a retry after a failure does not transcribe again.
    """
    today = today or date.today()
    progress = on_progress or (lambda url, step: None)
    results = []
    # Videos written during this run: even with --force, a Video submitted
    # twice in one batch (e.g. in two URL forms) is only regenerated once.
    written_now: set[str] = set()
    for url in urls:
        result = _distill_one(
            url,
            options,
            adapters,
            transcript_dir,
            TranscriptCache(cache_dir),
            today,
            progress,
            written_now,
        )
        if result.status is ResultStatus.CREATED and result.video_id:
            written_now.add(result.video_id)
        results.append(result)
        if on_result:
            on_result(result)
    return results


def _failed(url: str, message: str, video_id: str | None = None) -> VideoResult:
    return VideoResult(url, ResultStatus.FAILED, video_id, message)


def _same_language(a: str, b: str) -> bool:
    return a.lower().split("-")[0] == b.lower().split("-")[0]


def _pick_manual_track(
    tracks: list[CaptionTrack], language: str
) -> CaptionTrack | None:
    """The manual track in the original language; auto-generated and
    translated tracks are never used."""
    manual = [t for t in tracks if t.is_manual and _same_language(t.language, language)]
    exact = [t for t in manual if t.language.lower() == language.lower()]
    return (exact or manual or [None])[0]


def _distill_one(
    url: str,
    options: Options,
    adapters: Adapters,
    transcript_dir: Path,
    cache: TranscriptCache,
    today: date,
    progress: Callable[[str, str], None],
    written_now: set[str],
) -> VideoResult:
    try:
        video_id = extract_video_id(url)
    except InvalidVideoUrl as error:
        return _failed(url, str(error))

    # Decided from the Video ID alone, before the VideoSource is touched.
    try:
        existing = _find_transcript_files(transcript_dir, video_id)
    except OSError as error:
        return _failed(url, f"could not read Transcript folder: {error}", video_id)
    skipped = _skip_result(url, video_id, existing, options, written_now)
    if skipped:
        # Already distilled: a cache entry left by an earlier failed run is stale.
        _discard_cache_entry(cache, video_id, url, progress)
        return skipped

    source = adapters.video_source
    try:
        progress(url, "reading Video information")
        metadata = source.get_metadata(video_id)
        segments, language, transcript_source = _get_cached_or_new_transcript(
            url, video_id, metadata, options, adapters, cache, progress
        )
        progress(url, "summarizing")
        raw_summary = adapters.summarizer.summarize(metadata, segments)
        output = validate_summarizer_output(raw_summary, metadata.duration_seconds)
        file_name = transcript_file_name(metadata, today)
        # Fail before the Notes write if the Transcript could not be written
        # anyway, so no Digest is left without its Transcript.
        _ensure_writable_dir(transcript_dir)
        progress(url, "writing Digest")
        # Digest first: if Notes fails, no Transcript file is written. A Digest
        # left behind by an earlier run whose Transcript write failed is
        # replaced, so a retry never creates a duplicate note.
        store = adapters.digest_store
        write_digest = store.replace if store.exists(video_id) else store.create
        write_digest(
            video_id,
            metadata.title.strip() or video_id,
            render_digest_html(metadata, output, file_name, today),
        )
    except VideoSourceError as error:
        return _failed(url, str(error), video_id)
    except TranscriberError as error:
        return _failed(url, f"transcription failed: {error}", video_id)
    except NoSpeechError as error:
        return _failed(url, str(error), video_id)
    except SummarizerError as error:
        return _failed(url, f"summarizing failed: {error}", video_id)
    except InvalidSummarizerOutput as error:
        return _failed(url, f"invalid Summarizer output: {error}", video_id)
    except DigestStoreError as error:
        return _failed(url, f"could not write Digest: {error}", video_id)
    except TranscriptDirError as error:
        return _failed(url, f"could not write Transcript: {error}", video_id)
    progress(url, "writing Transcript")
    try:
        path = _write_transcript(
            transcript_dir / file_name, metadata, language, transcript_source, segments
        )
    except OSError as error:
        return _failed(
            url,
            f"could not write Transcript: {error}; the Digest was already "
            "written and is replaced when you run the Video again"
            + (" with --force" if existing else ""),
            video_id,
        )
    # Only now that the new Transcript is safely written, remove the files of
    # earlier runs (their name may differ if title or date changed).
    stuck = _replace_transcript_files(path, existing)
    message = str(path)
    try:
        cache.remove(video_id)
    except OSError as error:
        message += f" (warning: could not remove cached Transcript: {error})"
    if stuck:
        names = ", ".join(old.name for old in stuck)
        message += f" (warning: could not remove old Transcript file(s): {names})"
    return VideoResult(url, ResultStatus.CREATED, video_id, message)


def _skip_result(
    url: str,
    video_id: str,
    existing: list[Path],
    options: Options,
    written_now: set[str],
) -> VideoResult | None:
    """A SKIPPED result if the Video must not be distilled now, else None.

    A repeat within the batch is always skipped, even with --force; a Video
    that is already distilled is skipped unless --force is given.
    """
    name = f": {existing[0].name}" if existing else ""
    if video_id in written_now:
        message = f"already distilled earlier in this run{name}"
    elif existing and not options.force:
        message = (
            f"already distilled, Transcript exists{name} (use --force to regenerate)"
        )
    else:
        return None
    return VideoResult(url, ResultStatus.SKIPPED, video_id, message)


def _replace_transcript_files(new_path: Path, old_files: list[Path]) -> list[Path]:
    """Remove the Transcript files of earlier runs; return those that could
    not be removed. All of them are tried."""
    stuck = []
    for old in old_files:
        # Case-insensitive file systems (APFS, iCloud Drive) treat a name that
        # differs only in case as the file just written: never delete it.
        if old.name.casefold() == new_path.name.casefold():
            continue
        try:
            old.unlink()
        except OSError:
            stuck.append(old)
    return stuck


_ICLOUD_PLACEHOLDER_SUFFIX = ".icloud"


def _find_transcript_files(transcript_dir: Path, video_id: str) -> list[Path]:
    """Transcript files of the Video: names ending in `[<video-id>].md`,
    matched case-sensitively, including iCloud placeholders of evicted files
    (`.<name>.icloud`). Partial `.tmp` files do not match. Raises OSError if
    the folder cannot be read."""
    if not transcript_dir.is_dir():
        return []
    suffix = f"[{video_id}].md"
    placeholder_suffix = suffix + _ICLOUD_PLACEHOLDER_SUFFIX
    found = []
    for p in transcript_dir.iterdir():
        is_placeholder = p.name.startswith(".") and p.name.endswith(placeholder_suffix)
        if (p.name.endswith(suffix) or is_placeholder) and p.is_file():
            found.append(p)
    # Real files first, so messages name a file the user can open.
    return sorted(found, key=lambda p: (p.name.endswith(".icloud"), p.name))


class TranscriptDirError(Exception):
    """The Transcript folder does not exist and cannot be created, or is not
    writable."""


def _ensure_writable_dir(directory: Path) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory):
            pass
    except OSError as error:
        raise TranscriptDirError(f"{directory}: {error}") from error


def _discard_cache_entry(
    cache: TranscriptCache,
    video_id: str,
    url: str,
    progress: Callable[[str, str], None],
) -> None:
    try:
        cache.remove(video_id)
    except OSError as error:
        progress(url, f"could not remove cached Transcript: {error}")


def _get_cached_or_new_transcript(
    url: str,
    video_id: str,
    metadata: VideoMetadata,
    options: Options,
    adapters: Adapters,
    cache: TranscriptCache,
    progress: Callable[[str, str], None],
) -> tuple[list[Segment], str, TranscriptSource]:
    """The cached Transcript if usable, else a new one, which is cached at once.

    `--transcribe` does not reuse a cached captions Transcript (it asks for
    Whisper); a cached Whisper Transcript is what it would produce anyway.
    An unreadable or invalid entry is ignored and replaced.
    """
    try:
        cached = cache.load(video_id)
    except TranscriptCacheError as error:
        progress(url, f"ignoring unusable cached Transcript ({error})")
        cached = None
    if cached and options.transcribe and cached.source is TranscriptSource.CAPTIONS:
        progress(url, "ignoring cached captions Transcript (--transcribe given)")
    elif cached:
        progress(url, f"using cached Transcript ({cached.source.value})")
        return cached.segments, cached.language, cached.source

    segments, language, transcript_source = _get_transcript(
        url, video_id, metadata, options, adapters, progress
    )
    try:
        cache.store(video_id, CachedTranscript(segments, language, transcript_source))
    except OSError as error:
        # The cache only speeds up a retry; the run itself can continue.
        progress(url, f"could not cache Transcript: {error}")
    return segments, language, transcript_source


class NoSpeechError(Exception):
    """Whisper found no speech in the audio."""


def _get_transcript(
    url: str,
    video_id: str,
    metadata: VideoMetadata,
    options: Options,
    adapters: Adapters,
    progress: Callable[[str, str], None],
) -> tuple[list[Segment], str, TranscriptSource]:
    """Segments, language and source of the Transcript.

    Manual captions in the original language win. Whisper is used if
    `options.transcribe` is set, if there are no such captions (this includes
    an unknown original language, which Whisper detects itself) or if they
    contain no text or cannot be read. The reason is reported as progress.
    """
    source = adapters.video_source
    language = metadata.original_language
    if options.transcribe:
        reason = "--transcribe given"
    elif not language:
        reason = "original language unknown"
    else:
        track = _pick_manual_track(source.list_caption_tracks(video_id), language)
        if track is None:
            reason = f"no manual captions in the original language ({language})"
        else:
            progress(url, "downloading captions")
            try:
                segments = source.get_caption_segments(video_id, track)
            except VideoSourceError as error:
                # The Video can still be transcribed; say why captions were not used.
                reason = f"manual captions ({track.language}) unreadable: {error}"
            else:
                if segments:
                    return segments, language, TranscriptSource.CAPTIONS
                reason = f"manual captions ({track.language}) contain no text"
    progress(url, f"{reason}; transcribing with Whisper")
    return _transcribe(url, video_id, adapters, progress)


def _transcribe(
    url: str,
    video_id: str,
    adapters: Adapters,
    progress: Callable[[str, str], None],
) -> tuple[list[Segment], str, TranscriptSource]:
    # The audio is large and only needed for transcription: always delete it.
    audio_dir = Path(tempfile.mkdtemp(prefix="knowledge-distiller-audio-"))
    try:
        progress(url, "downloading audio")
        audio_file = adapters.video_source.download_audio(video_id, audio_dir)
        progress(url, "transcribing with Whisper")
        result = adapters.transcriber.transcribe(audio_file)
    finally:
        shutil.rmtree(audio_dir, ignore_errors=True)
    if not result.segments:
        raise NoSpeechError("Whisper found no speech in the Video")
    return result.segments, result.language, TranscriptSource.WHISPER


def _write_transcript(
    path: Path,
    metadata: VideoMetadata,
    language: str,
    source: TranscriptSource,
    segments: list[Segment],
) -> Path:
    text = render_transcript(metadata, language, source, segments)
    write_atomically(path, text)
    return path
