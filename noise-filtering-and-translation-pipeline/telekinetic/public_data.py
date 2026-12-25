"""Real Muse 2 motor-imagery recordings (19 people: left, right, relaxed; MIT licence).

https://www.kaggle.com/datasets/muhammadatefelkaffas/eeg-muse2-motor-imagery-brain-electrical-activity
Muse Monitor CSV files are converted to the recording format of protocol.py.
"""
import csv
import io
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from . import CHANNELS, FS, ROOT
from .protocol import save_recording

URL = ("https://www.kaggle.com/api/v1/datasets/download/muhammadatefelkaffas/"
       "eeg-muse2-motor-imagery-brain-electrical-activity")
FOLDER = ROOT.parent / "datasets" / "muse2_motor_imagery"
MARKERS = {"/Marker/1": "left", "/Marker/2": "right", "/Marker/3": "rest"}
IMU = [f"{kind}_{axis}" for kind in ("Accelerometer", "Gyro") for axis in "XYZ"]


def _seconds(text):
    return datetime.fromisoformat(text).timestamp()


def convert_file(zip_path, name, target):
    """One CSV -> one .npz. Returns (file name, seconds, {label: blocks})."""
    eeg, imu, marks, jumps = [], [], [], []
    previous, first = None, None
    with zipfile.ZipFile(zip_path) as z, z.open(name) as raw:
        reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"))
        head = next(reader)
        at = {c: i for i, c in enumerate(head)}
        cols = [at[f"RAW_{c}"] for c in CHANNELS]
        lo, hi = at[IMU[0]], at[IMU[-1]] + 1
        for row in reader:
            if len(row) == len(head) and row[-1] in MARKERS:
                marks.append((MARKERS[row[-1]], len(eeg)))
            if len(row) <= cols[-1] or not row[cols[0]]:
                continue  # event rows carry no samples
            now = row[0]
            if now != previous:
                seconds = _seconds(now)
                first = seconds if first is None else first
                if previous is not None and seconds - last > 1.5:
                    jumps.append((len(eeg), seconds - last))  # the app received nothing
                previous, last = now, seconds
            eeg.append([float(row[c] or "nan") for c in cols])
            if len(eeg) % 5 == 0:  # the app repeats IMU values on every EEG row
                imu.append([float(v or "nan") for v in row[lo:hi]])
    # Muse Monitor writes 0..1682 uV; muselsl (and this pipeline) uses -1000..1000 uV.
    eeg = (np.asarray(eeg) / 0.4108391 - 2048) * 0.48828125
    t = np.arange(len(eeg)) / FS
    for index, gap in jumps:
        t[index:] += gap
    cues = []
    for i, (label, start) in enumerate(marks):
        stop = marks[i + 1][1] if i + 1 < len(marks) else len(eeg)
        if stop - start >= 5 * FS:
            cues.append((label, float(t[start]), float(t[stop - 1]), len(cues)))
    save_recording(Path(target) / (Path(name).stem + ".npz"), eeg, t, imu, t[4::5][:len(imu)], cues,
                   source="kaggle muse2 motor imagery", synthetic=False)
    counts = {k: sum(c[0] == k for c in cues) for k in MARKERS.values()}
    return name, round(float(t[-1])), counts


def prepare(workers=4):
    """Download and convert once; return the list of recordings."""
    target = FOLDER / "npz"
    done = target / "complete"
    if not done.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        archive = FOLDER / "data.zip"
        if not archive.exists() or not zipfile.is_zipfile(archive):
            print("Đang tải bộ dữ liệu Muse 2 (178 MB)...", flush=True)
            urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            files = sorted((i for i in z.infolist() if i.filename.endswith(".csv")),
                           key=lambda i: -i.file_size)
        with ProcessPoolExecutor(workers) as pool:
            jobs = [pool.submit(convert_file, archive, i.filename, target) for i in files]
            for job in jobs:
                print(*job.result(), flush=True)
        done.touch()
    return sorted(target.glob("*.npz"))
