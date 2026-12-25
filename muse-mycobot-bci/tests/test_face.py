import json
from pathlib import Path

import numpy as np
import pytest
from synthetic import FakeSource, make_stream

from muse_mycobot.cli import build_parser, run_face
from muse_mycobot.decoding.clench import ClenchDetector
from muse_mycobot.face import (CLOSED, OPEN, FaceStateTracker, latest_calibration_threshold,
                               watch_face)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "dry_run.toml"


def watch(times, samples, threshold=0.35, confirm=2, **kwargs):
    lines = []
    counts = watch_face(FakeSource(times, samples), FaceStateTracker(threshold, confirm),
                        ClenchDetector(), seconds=times[-1] - times[0] + 2, log=lines.append,
                        **kwargs)
    return counts, lines


def test_tells_eyes_open_then_clench_from_eyes_closed_then_clench():
    times, samples = make_stream(20, alpha=((6, 14),), clench=(4.2, 11.3))
    counts, lines = watch(times, samples)
    assert counts["open_then_clench"] == 1 and counts["closed_then_clench"] == 1
    assert counts["unknown_then_clench"] == 0
    clenches = [line for line in lines if "NGHIẾN RĂNG" in line]
    assert "MỞ MẮT rồi NGHIẾN RĂNG" in clenches[0]
    assert "NHẮM MẮT rồi NGHIẾN RĂNG" in clenches[1]
    changes = [line for line in lines if "-> " in line and "alpha" not in line]
    assert [c.split("-> ")[1] for c in changes] == ["MỞ MẮT", "NHẮM MẮT", "MỞ MẮT"]


def test_one_odd_second_does_not_flip_the_eyes():
    times, samples = make_stream(8, alpha=((4, 5),))
    counts, lines = watch(times, samples)
    assert counts["eyes_changes"] == 1  # only the first "eyes open"
    assert not any("NHẮM MẮT" in line for line in lines)


def test_a_clench_does_not_read_as_eyes_open():
    # Muscle noise hides alpha: the clenched seconds must not reopen closed eyes.
    times, samples = make_stream(16, alpha=((4, 16),), clench=(9.0, 9.6, 10.2, 10.8))
    counts, lines = watch(times, samples, confirm=1)
    changes = [line.split("-> ")[1] for line in lines if "-> " in line and "alpha" not in line]
    assert changes == ["MỞ MẮT", "NHẮM MẮT"]


def test_bad_signal_makes_the_eyes_unknown():
    times, samples = make_stream(10, alpha=((5, 10),))
    samples[:, 256 * 6 + 3] = np.nan
    counts, lines = watch(times, samples, confirm=1)
    assert any("tín hiệu lỗi" in line for line in lines)
    assert any("CHƯA RÕ MẮT" in line for line in lines)


def test_writes_a_json_lines_log(tmp_path):
    times, samples = make_stream(14, alpha=((6, 14),), clench=(11.3,))
    path = tmp_path / "face.jsonl"
    watch(times, samples, log_path=path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {"window", "eyes", "clench"} <= {r["event"] for r in records}
    clench = next(r for r in records if r["event"] == "clench")
    assert clench["eyes"] == CLOSED
    assert any(r["event"] == "eyes" and r["eyes"] == OPEN for r in records)


def test_threshold_comes_from_the_newest_calibration(tmp_path, capsys):
    folder = tmp_path / "cal"
    folder.mkdir()
    (folder / "calibration-20260101-000000.json").write_text('{"alpha": {"threshold": 0.9}}')
    (folder / "calibration-20260202-000000.json").write_text('{"alpha": {"threshold": 0.35}}')
    (folder / "calibration-20260303-000000.json").write_text('{"alpha": null}')
    assert latest_calibration_threshold(folder)[0] == 0.35
    times, samples = make_stream(10, alpha=((5, 10),))
    args = build_parser().parse_args(
        ["face", "--config", str(CONFIG), "--calibration", str(folder), "--seconds", "12"])
    assert run_face(args, source=FakeSource(times, samples)) == 0
    output = capsys.readouterr().out
    assert "ngưỡng alpha 0.350" in output and "NHẮM MẮT" in output


def test_face_needs_a_threshold(tmp_path):
    args = build_parser().parse_args(
        ["face", "--config", str(CONFIG), "--calibration", str(tmp_path)])
    with pytest.raises(ValueError, match="calibrate"):
        run_face(args, source=FakeSource(*make_stream(2)))
