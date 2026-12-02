import pytest

from knowledge_distiller.progress import CoarsePercent, parse_whisper_progress


def test_coarse_percent_reports_each_step_once():
    reported = []
    percent = CoarsePercent(reported.append)

    for value in [0, 3, 9.9, 10, 12, 19, 25, 25.5, 99, 100]:
        percent.update(value)

    assert reported == [10, 20, 90, 100]


def test_coarse_percent_skips_steps_it_jumped_over_and_never_goes_back():
    reported = []
    percent = CoarsePercent(reported.append)

    percent.update(45)
    percent.update(30)

    assert reported == [40]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("whisper_print_progress_callback: progress =  45%\n", 45),
        ("whisper_print_progress_callback: progress = 5%", 5),
        ("whisper_init_state: kv self size = 1 MB", None),
        ("", None),
    ],
)
def test_parse_whisper_progress(line, expected):
    assert parse_whisper_progress(line) == expected
