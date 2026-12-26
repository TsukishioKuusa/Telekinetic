"""Load a muse-mycobot raw recording (CSV + cues JSON) as an MNE Raw for universal-brain."""

import json
from pathlib import Path

import mne
import numpy as np

CHANNELS = ["TP9", "AF7", "AF8", "TP10"]
FS = 256.0


def load(csv_path: str | Path):
    csv_path = Path(csv_path)
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    t, uv = data[:, 0], data[:, 1:].T
    # Muse samples are evenly spaced at 256 Hz; elapsed_s starts at 0.
    info = mne.create_info(CHANNELS, FS, ch_types="eeg")
    raw = mne.io.RawArray(np.nan_to_num(uv) * 1e-6, info, verbose=False)  # volts
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"), verbose=False)
    cues_path = csv_path.with_name(csv_path.stem + "-cues.json")
    cues = json.loads(cues_path.read_text())["cues"]
    return raw, t, cues


def segments(cues, end_s):
    """(label, start, end) of each cued phase, the cue to the next cue."""
    out = []
    for cue, nxt in zip(cues, cues[1:] + [{"t": end_s}]):
        out.append((cue["label"], cue["t"], nxt["t"]))
    return out
