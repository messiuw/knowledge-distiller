from pathlib import Path

import pytest
from fakes import MANUAL_EN, FakeDigestStore, FakeSummarizer, FakeVideoSource, run, summary_output

from knowledge_distiller.pipeline import Segment, VideoStatus


def test_creates_digest_with_metadata_summary_and_linked_key_points(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add(
        "dQw4w9WgXcQ",
        title="Sleep & <Health>",
        channel="Dr. K",
        duration_seconds=3725,
        tracks={MANUAL_EN: [Segment(0.0, "Hello.")]},
    )
    summarizer = FakeSummarizer(
        summary_output(
            summary="Schlaf ist wichtig. Zu wenig schadet der Gesundheit.",
            key_points=[
                ("00:00", "Erste Aussage."),
                ("01:05", "Zweite Aussage."),
                ("[10:00]", "Dritte Aussage."),
                ("59:59", "Vierte <Aussage>."),
                ("1:02:05", "Fünfte Aussage."),
            ],
        )
    )
    store = FakeDigestStore()

    [result] = run(
        source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", summarizer=summarizer, digest_store=store
    )

    assert result.status is VideoStatus.CREATED
    [digest] = store.digests
    assert digest.video_id == "dQw4w9WgXcQ"
    assert digest.title == "Sleep & <Health>"
    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert digest.html == (
        "<h1>Sleep &amp; &lt;Health&gt;</h1>"
        "<div>Kanal: Dr. K</div>"
        f'<div>Video: <a href="{url}">{url}</a></div>'
        "<div>Dauer: 1:02:05</div>"
        "<div>Verarbeitet: 2026-12-02</div>"
        "<div>Transcript: 2026-12-02 Sleep &amp; Health [dQw4w9WgXcQ].md</div>"
        "<h2>Zusammenfassung</h2>"
        "<div>Schlaf ist wichtig. Zu wenig schadet der Gesundheit.</div>"
        "<h2>Kernaussagen</h2>"
        "<ul>"
        f'<li><a href="{url}&amp;t=0s">[00:00]</a> Erste Aussage.</li>'
        f'<li><a href="{url}&amp;t=65s">[01:05]</a> Zweite Aussage.</li>'
        f'<li><a href="{url}&amp;t=600s">[10:00]</a> Dritte Aussage.</li>'
        f'<li><a href="{url}&amp;t=3599s">[59:59]</a> Vierte &lt;Aussage&gt;.</li>'
        f'<li><a href="{url}&amp;t=3725s">[1:02:05]</a> Fünfte Aussage.</li>'
        "</ul>"
    )


def test_summarizer_receives_the_transcript(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(75.0, "Hello there.")]})
    summarizer = FakeSummarizer()

    [result] = run(source, tmp_path, "https://youtu.be/dQw4w9WgXcQ", summarizer=summarizer)

    assert result.transcript_file is not None
    assert summarizer.transcripts == [result.transcript_file.read_text()]


def five_points(first_start: str = "00:10", first_text: str = "Aussage.") -> list[tuple[str, str]]:
    return [(first_start, first_text)] + [(f"00:{20 + i:02d}", "Aussage.") for i in range(4)]


@pytest.mark.parametrize(
    "output",
    [
        pytest.param("Sorry, I cannot help with that.", id="not JSON"),
        pytest.param("[]", id="not an object"),
        pytest.param('{"key_points": []}', id="summary missing"),
        pytest.param(summary_output(summary="  "), id="summary empty"),
        pytest.param('{"summary": 3, "key_points": []}', id="summary not text"),
        pytest.param('{"summary": "Gut.", "key_points": "none"}', id="key points not a list"),
        pytest.param(summary_output(key_points=five_points()[:4]), id="four key points"),
        pytest.param(summary_output(key_points=five_points() * 2 + [("00:01", "x")]), id="eleven"),
        pytest.param(summary_output(key_points=five_points("abc")), id="start not a time"),
        pytest.param(summary_output(key_points=five_points("00:75")), id="seconds over 59"),
        pytest.param(summary_output(key_points=five_points("10:01")), id="start after video end"),
        pytest.param(summary_output(key_points=five_points(first_text=" ")), id="key point empty"),
        pytest.param('{"summary": "Gut.", "key_points": [1, 2, 3, 4, 5]}', id="key point no obj"),
    ],
)
def test_invalid_summarizer_output_fails_without_writing_anything(
    tmp_path: Path, output: str
) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", duration_seconds=600, tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    store = FakeDigestStore()

    [result] = run(
        source,
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        summarizer=FakeSummarizer(output),
        digest_store=store,
    )

    assert result.status is VideoStatus.FAILED
    assert result.reason is not None
    assert result.reason.startswith("Invalid Summarizer output: ")
    assert store.digests == []
    assert list(tmp_path.iterdir()) == []


def test_accepts_summarizer_output_wrapped_in_a_code_fence(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    store = FakeDigestStore()
    output = f"Hier ist das Ergebnis:\n```json\n{summary_output()}\n```\n"

    [result] = run(
        source,
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        summarizer=FakeSummarizer(output),
        digest_store=store,
    )

    assert result.status is VideoStatus.CREATED
    assert len(store.digests) == 1


def test_summarizer_failure_writes_neither_digest_nor_transcript_file(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    store = FakeDigestStore()

    [result] = run(
        source,
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        summarizer=FakeSummarizer(error="claude exited with status 1"),
        digest_store=store,
    )

    assert result.status is VideoStatus.FAILED
    assert result.reason == "Summarization failed: claude exited with status 1"
    assert store.digests == []
    assert list(tmp_path.iterdir()) == []


def test_digest_store_failure_writes_no_transcript_file(tmp_path: Path) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})

    [result] = run(
        source,
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        digest_store=FakeDigestStore(error="Notes is not reachable"),
    )

    assert result.status is VideoStatus.FAILED
    assert result.reason == "Could not write Digest: Notes is not reachable"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("points", "status"),
    [
        (3, VideoStatus.CREATED),
        (4, VideoStatus.CREATED),
        (2, VideoStatus.FAILED),
        (5, VideoStatus.FAILED),
    ],
)
def test_enforces_configured_key_point_bounds(
    tmp_path: Path, points: int, status: VideoStatus
) -> None:
    source = FakeVideoSource()
    source.add("dQw4w9WgXcQ", tracks={MANUAL_EN: [Segment(0.0, "Hi.")]})
    output = summary_output(key_points=five_points()[:points])

    [result] = run(
        source,
        tmp_path,
        "https://youtu.be/dQw4w9WgXcQ",
        summarizer=FakeSummarizer(output),
        min_key_points=3,
        max_key_points=4,
    )

    assert result.status is status
