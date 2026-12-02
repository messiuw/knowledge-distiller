import json

from knowledge_distiller.models import Segment
from knowledge_distiller.video_source import parse_json3, pick_manual_caption_url


def fmt(url):
    return [{"ext": "vtt", "url": "x"}, {"ext": "json3", "url": url}]


def test_picks_manual_track_in_original_language_only():
    info = {
        "language": "de",
        "subtitles": {"en": fmt("en-url"), "de": fmt("de-url")},
        "automatic_captions": {"de": fmt("auto-url")},
    }
    assert pick_manual_caption_url(info) == "de-url"


def test_ignores_auto_generated_and_translated_captions():
    info = {
        "language": "de",
        "subtitles": {"en": fmt("en-url")},
        "automatic_captions": {"de": fmt("auto-url")},
    }
    assert pick_manual_caption_url(info) is None


def test_unknown_original_language_yields_no_captions():
    assert pick_manual_caption_url({"subtitles": {"en": fmt("u")}}) is None


def test_regional_variant_matches_original_language():
    info = {"language": "en", "subtitles": {"en-US": fmt("us-url")}}
    assert pick_manual_caption_url(info) == "us-url"


def test_parse_json3_joins_pieces_and_skips_empty_events():
    raw = json.dumps(
        {
            "events": [
                {"tStartMs": 1500, "segs": [{"utf8": "Hello "}, {"utf8": "world"}]},
                {"tStartMs": 2000, "segs": [{"utf8": "\n"}]},
                {"tStartMs": 3000},
            ]
        }
    )
    assert parse_json3(raw) == [Segment(1.5, "Hello world")]
