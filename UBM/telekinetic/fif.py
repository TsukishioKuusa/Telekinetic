"""Recording (.npz) -> MNE raw file (.fif), the input that Meta's `load_processor` reads.

    processor = load_processor("tiny", device="eeg")
    inputs = processor("..._raw.fif", starts=[0, 8, 16], duration=8)

Every recorded EEG sample is kept as it is (unfiltered, stored in volts as MNE requires).
MNE needs an even sampling rate, so samples lost over Bluetooth are filled with a straight
line and marked with a BAD_lost annotation. Cues become annotations. Acceleration (g) and
rotation (deg/s) are `misc` channels, interpolated from 52 to 256 Hz. The .npz stays the
original: the .fif is made from it.
"""
import json
from pathlib import Path

import numpy as np

from . import CHANNELS, FS

IMU_NAMES = ("ACC_X", "ACC_Y", "ACC_Z", "GYRO_X", "GYRO_Y", "GYRO_Z")


def regular(eeg, eeg_t):
    """Put lost samples back as places to fill: (samples with NaN, times), one row per 1/256 s."""
    steps = np.maximum(np.round(np.diff(eeg_t) * FS).astype(int), 1)
    place = np.concatenate([[0], np.cumsum(steps)])
    x = np.full((place[-1] + 1, eeg.shape[1]), np.nan)
    x[place] = eeg
    return x, np.interp(np.arange(len(x)), place, eeg_t)


def runs(flags):
    """(first, one past last) of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]]).astype(int)))
    return edges.reshape(-1, 2)


def to_raw(rec):
    """MNE Raw with 4 EEG channels, 6 motion channels, cues and lost parts as annotations."""
    import mne
    if len(rec["eeg"]) < 2:
        raise ValueError("Bản ghi không có dữ liệu EEG.")
    x, times = regular(np.asarray(rec["eeg"], float), np.asarray(rec["eeg_t"], float))
    lost = ~np.isfinite(x)
    if lost.all(axis=0).any():
        raise ValueError("Có kênh EEG không nhận được mẫu nào.")
    index = np.arange(len(x))
    for c in range(x.shape[1]):
        x[:, c] = np.interp(index, index[~lost[:, c]], x[~lost[:, c], c])
    names, kinds, parts = list(CHANNELS), ["eeg"] * len(CHANNELS), [x.T * 1e-6]
    imu, imu_t = np.asarray(rec["imu"], float), np.asarray(rec["imu_t"], float)
    if np.isfinite(imu).all(axis=1).sum() > 1:
        order = np.argsort(imu_t, kind="stable")
        order = order[np.isfinite(imu[order]).all(axis=1)]
        parts.append(np.stack([np.interp(times, imu_t[order], imu[order, k]) for k in range(6)]))
        names, kinds = names + list(IMU_NAMES), kinds + ["misc"] * 6
    info = mne.create_info(names, FS, kinds)
    info["line_freq"] = 50.0
    raw = mne.io.RawArray(np.vstack(parts), info, verbose="ERROR")
    raw.set_montage("standard_1005", on_missing="ignore", verbose="ERROR")
    raw.info["description"] = json.dumps(rec.get("meta", {}), ensure_ascii=True)
    # A cue is placed by sample, not by clock, so it stays on the same samples as in the .npz.
    marks = []
    for label, start, stop, _ in rec["cues"]:
        first, last = np.searchsorted(times, (start, stop))
        if first < len(times):
            marks.append((first / FS, (min(last, len(times)) - first) / FS, label))
    marks += [(a / FS, (b - a) / FS, "BAD_lost") for a, b in runs(lost.any(axis=1))]
    if marks:
        raw.set_annotations(mne.Annotations(*zip(*marks)), verbose="ERROR")
    return raw


def convert(path, target=None):
    """Write <name>_raw.fif next to <name>.npz and return its path."""
    from .protocol import load_recording
    path = Path(path)
    target = Path(target) if target else path.with_name(path.stem + "_raw.fif")
    to_raw(load_recording(path)).save(target, overwrite=True, verbose="ERROR")
    return target


def convert_after_recording(path):
    """Never lets a failed conversion look like a failed recording."""
    try:
        print("Đã lưu", convert(path))
    except Exception as error:
        print(f"Bản ghi .npz vẫn an toàn, nhưng chưa tạo được .fif: {error}\n"
              f"Thử lại: python -m telekinetic fif --input {path}")
