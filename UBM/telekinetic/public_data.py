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
# Small recordings with at least two cue blocks per class, for a quick look at real data.
SAMPLE = ("museMonitor_2024-06-02--09-47-17", "museMonitor_2024-06-12--13-38-16",
          "museMonitor_2024-06-21--01-47-40")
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


class _RemoteFile(io.RawIOBase):
    """Read parts of a file on a web server, so one recording does not need the whole archive."""

    def __init__(self, url):
        with self._get(url, 0, 0) as answer:
            self.url = answer.geturl()
            self.size = int(answer.headers["Content-Range"].split("/")[1])
        self.at = 0

    @staticmethod
    def _get(url, first, last):
        return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"}))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.size)[whence] + offset
        return self.at

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.at)
        if count <= 0:
            return 0
        with self._get(self.url, self.at, self.at + count - 1) as answer:
            data = answer.read()
        buffer[:len(data)] = data
        self.at += len(data)
        return len(data)


def sample(folder=ROOT / "recordings" / "public"):
    """Fetch only the SAMPLE recordings (about 15 MB instead of 178) and return their paths."""
    folder = Path(folder)
    found = {name: next(iter(folder.glob(f"{name}*.npz")), None) for name in SAMPLE}
    if not all(found.values()):
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BufferedReader(_RemoteFile(URL), 1 << 16)) as remote:
            for name in (n for n, path in found.items() if path is None):
                full = next(n for n in remote.namelist() if n.startswith(name))
                print("Đang tải", full, flush=True)
                small = folder / "part.zip"
                with zipfile.ZipFile(small, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(full, remote.read(full))
                convert_file(small, full, folder)
                small.unlink()
                found[name] = folder / f"{Path(full).stem}.npz"
    return list(found.values())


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
