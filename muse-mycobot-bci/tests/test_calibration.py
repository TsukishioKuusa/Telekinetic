import json

from synthetic import FakeSource, make_stream

from muse_mycobot.calibration import calibrate, suggest_threshold
from muse_mycobot.decoding.clench import ClenchDetector

SECONDS = 10  # eyes open 5-15 s, eyes closed 20-30 s, clench cues at 35, 40, 45 s


def run(tmp_path, alpha=((20, 30),), clench=(35.3, 40.3, 45.3)):
    times, samples = make_stream(52, alpha=alpha, clench=clench)
    lines = []
    summary = calibrate(FakeSource(times, samples), ClenchDetector(), 256, SECONDS, tmp_path,
                        log=lines.append)
    return summary, lines


def test_calibration_separates_eyes_open_from_closed_and_checks_clenches(tmp_path):
    summary, lines = run(tmp_path)
    assert summary["alpha"]["eyes_closed_trigger_rate"] == 1.0
    assert summary["alpha"]["eyes_open_trigger_rate"] <= 0.1
    assert summary["clench_hits"] == 3 and summary["clench_false_detections"] == 0
    assert not any("WARNING" in line for line in lines)
    saved = json.loads(next(tmp_path.glob("calibration-*.json")).read_text())
    assert saved["alpha"] == summary["alpha"]


def test_calibration_warns_about_useless_results(tmp_path):
    _, lines = run(tmp_path, alpha=(), clench=(35.3, 50.5))
    warnings = [line for line in lines if "WARNING" in line]
    assert len(warnings) == 2


def test_threshold_is_the_95th_percentile_of_eyes_open():
    result = suggest_threshold([i / 100 for i in range(100)], [0.99])
    assert result["threshold"] == 0.94
