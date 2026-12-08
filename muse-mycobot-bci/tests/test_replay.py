import csv
from pathlib import Path

import pytest

from muse_mycobot.acquisition.replay import ReplayError, read_windows
from muse_mycobot.decoding.signal import validate_window
from muse_mycobot.types import SignalQuality

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_eeg.csv"


def test_fixture_replays_complete_one_second_windows():
    windows = list(read_windows(FIXTURE))
    assert len(windows) == 4
    assert [window.samples_uv.shape for window in windows] == [(4, 256)] * 4
    assert [window.start_time_s for window in windows] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("header", "rows"),
    [
        (["time", "TP9", "AF7", "AF8", "TP10"], [["0", "1", "2", "3", "4"]]),
        (
            ["elapsed_s", "TP9", "AF7", "AF8", "TP10"],
            [["0", "not-a-number", "2", "3", "4"]],
        ),
        (
            ["elapsed_s", "TP9", "AF7", "AF8", "TP10"],
            [["0", "1", "2", "3", "4"], ["0", "1", "2", "3", "4"]],
        ),
    ],
)
def test_bad_csv_input_is_rejected(tmp_path, header, rows):
    path = tmp_path / "bad.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    with pytest.raises(ReplayError):
        list(read_windows(path))


def test_replay_timeout_uses_injected_clock():
    calls = iter([0.0, 0.0, 2.0])
    with pytest.raises(TimeoutError):
        list(read_windows(FIXTURE, timeout_s=1, clock=lambda: next(calls)))


def test_missing_time_bucket_becomes_an_invalid_window(tmp_path):
    path = tmp_path / "gap.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", "TP9", "AF7", "AF8", "TP10"])
        writer.writerow(["0", "1", "2", "3", "4"])
        writer.writerow(["2", "1", "2", "3", "4"])

    windows = list(read_windows(path))
    assert len(windows) == 3
    assert validate_window(windows[1]) == SignalQuality.MISSING
