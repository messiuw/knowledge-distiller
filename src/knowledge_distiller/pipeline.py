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
from knowledge_distiller.transcript import (
    format_timestamp,
    render_transcript,
    transcript_file_name,
)
from knowledge_distiller.transcript_cache import (
    CachedTranscript,
    TranscriptCache,
    TranscriptCacheError,
)
from knowledge_distiller.urls import InvalidVideoUrl, extract_video_id
from knowledge_distiller.video_source import VideoSource, VideoSourceError

# Videos longer than this get a warning; they are still processed in one piece.
LONG_VIDEO_SECONDS = 3 * 3600


@dataclass(frozen=True)
class Options:
    """Behavior switches of a run."""

    # Use Whisper even if suitable captions exist.
    transcribe: bool = False
    # Regenerate Videos that are already distilled instead of skipping them.
    force: bool = False


@dataclass(frozen=True)
class Adapters:
    """The injected adapters."""

    video_source: VideoSource
    summarizer: Summarizer
    digest_store: DigestStore
    transcriber: Transcriber


@dataclass(frozen=True)
class Folders:
    """The folders the pipeline writes to."""

    # Transcript files of distilled Videos.
    transcripts: Path
    # Finished Transcripts of Videos that are not yet fully distilled, so a
    # retry after a failure does not transcribe again.
    cache: Path


def distill(
    urls: Sequence[str],
    options: Options,
    adapters: Adapters,
    folders: Folders,
    *,
    today: date | None = None,
    on_result: Callable[[VideoResult], None] | None = None,
    on_progress: Callable[[str, str], None] | None = None,
    on_notice: Callable[[str, str], None] | None = None,
) -> list[VideoResult]:
    """Distill each URL and return one result per URL, in input order.

    A failure for one Video never aborts the others. `on_result` is called
    with each result as soon as it is known; `on_progress` with the URL and a
    short description of the step that is starting; `on_notice` with the URL
    and a complete sentence for a warning or an observation (e.g. a cache
    entry that was ignored).
    """
    run = _Run(
        options,
        adapters,
        folders,
        today or date.today(),
        on_progress or (lambda url, step: None),
        on_notice or (lambda url, text: None),
    )
    results = []
    for url in urls:
        result = run.distill_one(url)
        results.append(result)
        if on_result:
            on_result(result)
    return results


@dataclass(frozen=True)
class _Transcript:
    segments: list[Segment]
    language: str
    source: TranscriptSource
    # Set for Whisper Transcripts.
    whisper_model: str | None = None


class _Run:
    """The state of one `distill` call and the steps for one Video."""

    def __init__(
        self,
        options: Options,
        adapters: Adapters,
        folders: Folders,
        today: date,
        progress: Callable[[str, str], None],
        notice: Callable[[str, str], None],
    ) -> None:
        self._options = options
        self._adapters = adapters
        self._transcript_dir = folders.transcripts
        self._cache = TranscriptCache(folders.cache)
        self._today = today
        self._progress = progress
        self._notice = notice
        # Videos written during this run: even with --force, a Video submitted
        # twice in one batch (e.g. in two URL forms) is only regenerated once.
        self._written_now: set[str] = set()
        # Non-fatal problems of the Video being processed, added to its result.
        self._warnings: list[str] = []

    def distill_one(self, url: str) -> VideoResult:
        try:
            video_id = extract_video_id(url)
        except InvalidVideoUrl as error:
            return _failed(url, str(error))
        self._warnings = []
        try:
            result = self._process(url, video_id)
        except Exception as error:
            # Last resort, so that an unforeseen error fails this Video and
            # not the batch. It is reported, not hidden. (KeyboardInterrupt
            # and SystemExit are not Exceptions and still stop the run.)
            result = self._failed(url, video_id, f"unexpected error: {error!r}")
        if result.status is ResultStatus.CREATED:
            self._written_now.add(video_id)
        return result

    def _failed(self, url: str, video_id: str, message: str) -> VideoResult:
        return _failed(url, message + self._warning_text(), video_id)

    def _warning_text(self) -> str:
        return "".join(f" (warning: {warning})" for warning in self._warnings)

    def _process(self, url: str, video_id: str) -> VideoResult:
        # Decided from the Video ID alone, before the VideoSource is touched.
        try:
            existing = _find_transcript_files(self._transcript_dir, video_id)
        except OSError as error:
            return self._failed(
                url, video_id, f"could not read Transcript folder: {error}"
            )
        skipped = self._skip_result(url, video_id, existing)
        if skipped:
            return skipped

        try:
            self._progress(url, "reading Video information")
            metadata = self._adapters.video_source.get_metadata(video_id)
            self._warn_if_long(url, metadata)
            transcript = self._get_transcript(url, video_id, metadata)
            self._progress(url, "summarizing")
            raw_summary = self._adapters.summarizer.summarize(
                metadata, transcript.segments
            )
            output = validate_summarizer_output(raw_summary, metadata.duration_seconds)
            file_name = transcript_file_name(metadata, self._today)
            # Fail before the Notes write if the Transcript could not be
            # written anyway, so no Digest is left without its Transcript.
            _ensure_writable_dir(self._transcript_dir)
            self._progress(url, "writing Digest")
            # Digest first: if Notes fails, no Transcript file is written. A
            # Digest left behind by an earlier run whose Transcript write
            # failed is replaced, so a retry never creates a duplicate note.
            store = self._adapters.digest_store
            write_digest = store.replace if store.exists(video_id) else store.create
            write_digest(
                video_id,
                metadata.title.strip() or video_id,
                render_digest_html(metadata, output, file_name, self._today),
            )
        except VideoSourceError as error:
            return self._failed(url, video_id, str(error))
        except TranscriberError as error:
            return self._failed(url, video_id, f"transcription failed: {error}")
        except NoSpeechError as error:
            return self._failed(url, video_id, str(error))
        except SummarizerError as error:
            return self._failed(url, video_id, f"summarizing failed: {error}")
        except InvalidSummarizerOutput as error:
            return self._failed(url, video_id, f"invalid Summarizer output: {error}")
        except DigestStoreError as error:
            return self._failed(url, video_id, f"could not write Digest: {error}")
        except TranscriptDirError as error:
            return self._failed(url, video_id, f"could not write Transcript: {error}")
        return self._write_transcript_file(
            url, video_id, existing, file_name, metadata, transcript
        )

    def _warn_if_long(self, url: str, metadata: VideoMetadata) -> None:
        if metadata.duration_seconds <= LONG_VIDEO_SECONDS:
            return
        warning = (
            f"Video is {format_timestamp(metadata.duration_seconds)} long "
            f"(over {LONG_VIDEO_SECONDS // 3600} hours); processing without "
            "chunking may take a long time"
        )
        self._warnings.append(warning)
        self._notice(url, f"warning: {warning}")

    def _skip_result(
        self, url: str, video_id: str, existing: list[Path]
    ) -> VideoResult | None:
        """A SKIPPED result if the Video must not be distilled now, else None.

        A repeat within the batch is always skipped, even with --force; a Video
        that is already distilled is skipped unless --force is given.
        """
        name = f": {existing[0].name}" if existing else ""
        if video_id in self._written_now:
            message = f"already distilled earlier in this run{name}"
        elif existing and not self._options.force:
            message = (
                f"already distilled, Transcript exists{name} "
                "(use --force to regenerate)"
            )
        else:
            return None
        # The cache entry may be newer than the Transcript file (e.g. a failed
        # --force run), so it is kept and only mentioned.
        try:
            cached = self._cache.has_entry(video_id)
        except OSError:
            cached = False  # only a hint for the message
        if cached:
            message += "; a cached Transcript exists and will be used with --force"
        return VideoResult(url, ResultStatus.SKIPPED, video_id, message)

    def _write_transcript_file(
        self,
        url: str,
        video_id: str,
        existing: list[Path],
        file_name: str,
        metadata: VideoMetadata,
        transcript: _Transcript,
    ) -> VideoResult:
        self._progress(url, "writing Transcript")
        path = self._transcript_dir / file_name
        try:
            text = render_transcript(
                metadata, transcript.language, transcript.source, transcript.segments
            )
            write_atomically(path, text)
        except OSError as error:
            return self._failed(
                url,
                video_id,
                f"could not write Transcript: {error}; the Digest was already "
                "written and is replaced when you run the Video again"
                + (" with --force" if existing else ""),
            )
        # Only now that the new Transcript is safely written, remove the files
        # of earlier runs (their name may differ if title or date changed).
        stuck = _replace_transcript_files(path, existing)
        try:
            self._cache.remove(video_id)
        except OSError as error:
            self._warnings.append(f"could not remove cached Transcript: {error}")
        if stuck:
            names = ", ".join(old.name for old in stuck)
            self._warnings.append(f"could not remove old Transcript file(s): {names}")
        return VideoResult(
            url, ResultStatus.CREATED, video_id, str(path) + self._warning_text()
        )

    def _get_transcript(
        self, url: str, video_id: str, metadata: VideoMetadata
    ) -> _Transcript:
        """The cached Transcript if usable, else a new one, which is cached at
        once.

        `--transcribe` reuses a cached Transcript only if Whisper with the
        current model produced it. An unreadable or invalid entry is ignored
        and replaced.
        """
        try:
            cached = self._cache.load(video_id)
        except TranscriptCacheError as error:
            self._notice(url, f"ignoring unusable cached Transcript ({error})")
            cached = None
        if cached and self._cached_matches_request(url, cached):
            self._progress(url, f"using cached Transcript ({cached.source.value})")
            return _Transcript(
                cached.segments, cached.language, cached.source, cached.whisper_model
            )

        transcript = self._new_transcript(url, video_id, metadata)
        try:
            self._cache.store(
                video_id,
                CachedTranscript(
                    transcript.segments,
                    transcript.language,
                    transcript.source,
                    transcript.whisper_model,
                ),
            )
        except (OSError, ValueError) as error:
            # The cache only speeds up a retry; the run itself can continue.
            self._notice(url, f"could not cache Transcript: {error}")
            self._warnings.append(f"could not cache Transcript: {error}")
        return transcript

    def _cached_matches_request(self, url: str, cached: CachedTranscript) -> bool:
        if not self._options.transcribe:
            return True
        model = self._adapters.transcriber.model
        if cached.source is TranscriptSource.CAPTIONS:
            self._notice(
                url, "ignoring cached captions Transcript (--transcribe given)"
            )
            return False
        if cached.whisper_model != model:
            self._notice(
                url,
                f"ignoring cached Transcript made with Whisper model "
                f"{cached.whisper_model!r} (current: {model!r})",
            )
            return False
        return True

    def _new_transcript(
        self, url: str, video_id: str, metadata: VideoMetadata
    ) -> _Transcript:
        """Manual captions in the original language win. Whisper is used if
        `--transcribe` is given, if there are no such captions (this includes
        an unknown original language, which Whisper detects itself) or if they
        contain no text or cannot be read. The reason is reported as progress.
        """
        source = self._adapters.video_source
        language = metadata.original_language
        if self._options.transcribe:
            reason = "--transcribe given"
        elif not language:
            reason = "original language unknown"
        else:
            track = _pick_manual_track(source.list_caption_tracks(video_id), language)
            if track is None:
                reason = f"no manual captions in the original language ({language})"
            else:
                self._progress(url, "downloading captions")
                try:
                    segments = source.get_caption_segments(video_id, track)
                except VideoSourceError as error:
                    # The Video can still be transcribed; say why captions were
                    # not used.
                    reason = f"manual captions ({track.language}) unreadable: {error}"
                else:
                    if segments:
                        return _Transcript(
                            segments, language, TranscriptSource.CAPTIONS
                        )
                    reason = f"manual captions ({track.language}) contain no text"
        self._progress(url, f"{reason}; transcribing with Whisper")
        return self._transcribe(url, video_id)

    def _transcribe(self, url: str, video_id: str) -> _Transcript:
        # The audio is large and only needed for transcription: always delete it.
        try:
            audio_dir = Path(tempfile.mkdtemp(prefix="knowledge-distiller-audio-"))
        except OSError as error:
            raise TranscriberError(
                f"could not create a temporary folder for the audio: {error}"
            ) from error
        transcriber = self._adapters.transcriber
        try:
            self._progress(url, "downloading audio")
            audio_file = self._adapters.video_source.download_audio(video_id, audio_dir)
            self._progress(url, "transcribing with Whisper")
            result = transcriber.transcribe(audio_file)
        finally:
            shutil.rmtree(audio_dir, ignore_errors=True)
        if not result.segments:
            raise NoSpeechError("Whisper found no speech in the Video")
        return _Transcript(
            result.segments,
            result.language,
            TranscriptSource.WHISPER,
            transcriber.model,
        )


class NoSpeechError(Exception):
    """Whisper found no speech in the audio."""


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
