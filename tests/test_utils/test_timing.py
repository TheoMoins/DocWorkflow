"""Tests de l'enregistrement et du report des temps d'inférence (src/utils/timing.py)."""
from src.utils.timing import TIMINGS_FILE, Timer, read_timings, record_timing, timing_metrics


def test_record_and_replace(temp_dir):
    record_timing(temp_dir, "doc_a", 2, 10.0, device="gpu")
    record_timing(temp_dir, "doc_b", 1, 4.0, device="gpu")
    record_timing(temp_dir, "doc_a", 1, 6.0, device="gpu")  # reprise : remplace doc_a

    assert (temp_dir / TIMINGS_FILE).exists()
    assert read_timings(temp_dir) == {
        "doc_a": {"pages": 1, "seconds": 6.0, "device": "gpu"},
        "doc_b": {"pages": 1, "seconds": 4.0, "device": "gpu"},
    }


def test_timing_metrics(temp_dir):
    record_timing(temp_dir, "doc_a", 2, 10.0, device="gpu")
    record_timing(temp_dir, "doc_b", 1, 6.0, device="gpu")  # reprise partielle : 1 page sur 2
    page_scores = [
        {"document": "doc_a", "line_count": 30}, {"document": "doc_a", "line_count": 20},
        {"document": "doc_b", "line_count": 40}, {"document": "doc_b", "line_count": 40},
    ]

    m = timing_metrics(temp_dir, page_scores)

    assert m["time/total_seconds"] == 16.0
    assert m["time/pages_timed"] == 3
    assert abs(m["time/seconds_per_page"] - 16.0 / 3) < 1e-9
    # Par ligne : seulement doc_a, entièrement chronométré
    assert m["time/lines_timed"] == 50
    assert m["time/seconds_per_line"] == 10.0 / 50
    assert m["time/device"] == "gpu"


def test_timing_metrics_without_file(temp_dir):
    assert timing_metrics(temp_dir, [{"document": "d", "line_count": 3}]) == {}


def test_timer():
    with Timer() as t:
        sum(range(1000))
    assert t.seconds >= 0
