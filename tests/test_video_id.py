import pytest

from knowledge_distiller.urls import InvalidVideoUrl, extract_video_id

VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtube.com/watch?v={VIDEO_ID}",
        f"http://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://m.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}?t=42",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
        f"https://www.youtube-nocookie.com/embed/{VIDEO_ID}",
        f"https://www.youtube.com/live/{VIDEO_ID}",
        f"https://www.youtube.com/watch?feature=share&v={VIDEO_ID}&t=1m30s",
        f"https://www.youtube.com/watch?v={VIDEO_ID}&list=PL123&index=2",
        f"www.youtube.com/watch?v={VIDEO_ID}",
        f"  https://youtu.be/{VIDEO_ID}  ",
    ],
)
def test_extracts_video_id_from_every_url_form(url):
    assert extract_video_id(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "https://vimeo.com/123456789",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/playlist?list=PL123",
        "https://www.youtube.com/@somechannel",
        "https://youtu.be/",
    ],
)
def test_rejects_invalid_or_non_youtube_urls(url):
    with pytest.raises(InvalidVideoUrl):
        extract_video_id(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://[youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com:abc/watch?v=dQw4w9WgXcQ",
        "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        "file://youtube.com/watch?v=dQw4w9WgXcQ",
    ],
)
def test_malformed_urls_and_other_schemes_raise_invalid_video_url(url):
    with pytest.raises(InvalidVideoUrl):
        extract_video_id(url)
