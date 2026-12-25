import json

from synthetic import FakeSource, make_stream

from muse_mycobot.acquisition.replay import read_windows
from muse_mycobot.recording import build_script, record


def test_recording_saves_replayable_raw_csv_and_all_cues(tmp_path):
    end_s = build_script()[-1][0]
    times, samples = make_stream(int(end_s) + 2)
    lines = []
    path = record(FakeSource(times, samples), tmp_path, log=lines.append)
    windows = list(read_windows(path, 256, timeout_s=30))
    assert len(windows) >= int(end_s)
    meta = json.loads(next(tmp_path.glob("raw-*-cues.json")).read_text(encoding="utf-8"))
    assert meta["complete"] and meta["samples"] >= end_s * 256
    labels = [c["label"] for c in meta["cues"]]
    assert labels.count("blink2") == 8 and labels.count("clench") == 6
    assert lines[-1].startswith("saved ")


def test_stopped_recording_keeps_what_was_recorded(tmp_path):
    times, samples = make_stream(20)
    try:
        record(FakeSource(times, samples), tmp_path, log=lambda _: None)
    except RuntimeError:
        pass
    meta = json.loads(next(tmp_path.glob("raw-*-cues.json")).read_text(encoding="utf-8"))
    assert not meta["complete"] and meta["samples"] > 0
