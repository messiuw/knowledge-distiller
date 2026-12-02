import json

import pytest

from knowledge_distiller.digest import InvalidSummarizerOutput
from knowledge_distiller.models import Segment, VideoMetadata
from knowledge_distiller.summarizer import (
    SummarizerError,
    _result_text,
    build_prompt,
    extract_json,
)


def metadata(duration=600):
    return VideoMetadata("aaaaaaaaaaa", "T", "C", duration, "en")


def test_prompt_has_a_timestamp_roughly_every_ten_seconds():
    segments = [Segment(i * 4, f"s{i}") for i in range(10)]  # 0, 4, ..., 36

    prompt = build_prompt(metadata(), segments)

    assert "[0s] s0 s1 s2\n[12s] s3 s4 s5\n[24s] s6 s7 s8\n[36s] s9" in prompt


def test_prompt_omits_duration_when_unknown():
    prompt = build_prompt(metadata(0), [Segment(0, "x")])

    assert "Dauer" not in prompt
    assert "zwischen 0 und" not in prompt
    assert "Dauer: 600 Sekunden" in build_prompt(metadata(), [Segment(0, "x")])


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Hier ist das Ergebnis:\n{"a": 1}\nViel Spaß!',
    ],
)
def test_extract_json_tolerates_fences_and_surrounding_text(text):
    assert extract_json(text) == {"a": 1}


def test_unparseable_model_output_is_invalid_summarizer_output():
    with pytest.raises(InvalidSummarizerOutput):
        extract_json("no json here { broken")


def test_error_envelope_reports_the_cause_even_without_result():
    envelope = json.dumps({"is_error": False, "subtype": "error_max_turns"})

    with pytest.raises(SummarizerError, match="error_max_turns"):
        _result_text(envelope)

    envelope = json.dumps({"is_error": True, "subtype": "success", "result": "boom"})
    with pytest.raises(SummarizerError, match="boom"):
        _result_text(envelope)


def test_success_envelope_returns_result():
    assert _result_text(json.dumps({"subtype": "success", "result": "x"})) == "x"
