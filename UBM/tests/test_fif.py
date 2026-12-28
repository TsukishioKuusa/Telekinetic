"""Recording -> .fif: same samples, right units, cues in place, losses marked."""
import importlib.util

import numpy as np
import pytest

from telekinetic import CHANNELS, FS
from telekinetic import universal_brain as ub
from telekinetic.fif import IMU_NAMES, convert, to_raw
from telekinetic.protocol import save_recording

mne = pytest.importorskip("mne")
RATE = 255.979  # the real headband runs slightly slow


def recording(seconds=40, lose=None):
    rng = np.random.default_rng(0)
    n, t0 = int(seconds * FS), 6083469.94
    eeg, eeg_t = rng.normal(800, 20, (n, 4)), t0 + np.arange(n) / RATE
    imu_t = t0 + np.arange(int(seconds * 52)) / 52
    imu = rng.normal(0, 1, (len(imu_t), 6))
    cues = [("closed", t0 + 5, t0 + 15, 1), ("clench", t0 + 20, t0 + 25, 2)]
    if lose:
        keep = np.ones(n, bool)
        keep[slice(*lose)] = False
        eeg, eeg_t = eeg[keep], eeg_t[keep]
    return dict(eeg=eeg, eeg_t=eeg_t, imu=imu, imu_t=imu_t, cues=cues, meta={"subject": "P01"})


def write(tmp_path, rec):
    rec = dict(rec)
    meta = rec.pop("meta")
    return save_recording(tmp_path / "volunteer_1.npz", **rec, **meta)


def test_the_file_holds_the_same_samples_in_volts(tmp_path):
    rec = recording()
    target = convert(write(tmp_path, rec))
    assert target.name == "volunteer_1_raw.fif"
    raw = mne.io.read_raw_fif(target, preload=True, verbose="ERROR")
    assert raw.info["sfreq"] == FS and raw.ch_names == [*CHANNELS, *IMU_NAMES]
    assert raw.get_channel_types() == ["eeg"] * 4 + ["misc"] * 6
    assert np.allclose(raw.get_data("eeg").T * 1e6, rec["eeg"], atol=1e-3)
    assert '"P01"' in raw.info["description"]


def test_cues_start_on_the_same_sample(tmp_path):
    rec = recording()
    raw = to_raw(rec)
    assert list(raw.annotations.description) == ["closed", "clench"]
    for mark, (_, start, stop, _) in zip(raw.annotations, rec["cues"]):
        first = round(mark["onset"] * FS)
        assert first == np.searchsorted(rec["eeg_t"], start)
        assert mark["duration"] == pytest.approx(stop - start, abs=0.01)


def test_a_dropout_is_filled_marked_and_shifts_nothing():
    whole, lossy = recording(), recording(lose=(4000, 4500))
    raw = to_raw(lossy)
    data = raw.get_data("eeg").T * 1e6
    assert data.shape == whole["eeg"].shape and np.isfinite(data).all()
    assert np.allclose(data[4500:], whole["eeg"][4500:])
    bad = [a for a in raw.annotations if a["description"] == "BAD_lost"]
    assert [(round(a["onset"] * FS), round(a["duration"] * FS)) for a in bad] == [(4000, 500)]


def test_missing_packets_of_one_channel_are_marked():
    rec = recording()
    rec["eeg"][1000:1012, 2] = np.nan
    raw = to_raw(rec)
    assert np.isfinite(raw.get_data()).all()
    assert [a["description"] for a in raw.annotations].count("BAD_lost") == 1


def test_a_recording_without_motion_or_eeg():
    rec = recording()
    rec["imu"], rec["imu_t"] = np.empty((0, 6)), np.empty(0)
    assert to_raw(rec).ch_names == list(CHANNELS)
    rec["eeg"], rec["eeg_t"] = np.empty((0, 4)), np.empty(0)
    with pytest.raises(ValueError):
        to_raw(rec)


@pytest.mark.skipif(importlib.util.find_spec("universal_brain") is None
                    or not (ub.WEIGHTS / "tiny" / "model.safetensors").exists(),
                    reason="needs universal-brain and the tiny weights")
def test_the_package_reads_the_file_and_only_its_eeg_channels(tmp_path):
    from universal_brain import load_processor
    rec = recording()
    inputs = load_processor(ub.fetch("tiny"), device="eeg")(
        convert(write(tmp_path, rec)), starts=[0, 8, 16], duration=8)
    assert inputs["x"].shape == (3, 4, 1600)
    assert np.allclose(inputs["channel_positions"][0].numpy(), ub.positions(), atol=1e-3)
    team = ub.package_signal(rec["eeg"], "tiny").T  # what the team's own code feeds the model
    assert np.allclose(inputs["x"][1].numpy(), team[:, 1600:3200], atol=0.02)
