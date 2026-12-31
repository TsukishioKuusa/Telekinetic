"""Offline benchmark of the two-key pipeline on public Muse 2 recordings.

    Key 1 (proposal):      eyes closed, decided by
                             alpha     relative alpha power of the raw Muse signal (the live decoder)
                             bands_lr  raw band powers + logistic regression
                             ubm_lr    frozen Universal Brain embedding + logistic regression
                             eegnet    EEGNet trained end to end, the decoder of the current pipeline
    Key 2 (confirmation):  jaw clench, the deterministic ClenchDetector of muse-mycobot-bci

Data (both CC BY 4.0, downloaded by `fetch`):
  A  HEROIC, Zenodo 11493897: 13 people, 61 sessions (one duplicated person left out); 1 min eyes closed, 1 min eyes open, oddball task
  B  Lee et al. 2026, Figshare 30162868: Muse 2 part, 27 people; blinks (EB), jaw clenches with the eyes
     closed (BT), head turns with the eyes open (MVO) and closed (MVC), each between two rest minutes

Steps (run with the Python of UBM/.venv):
    python benchmark/twokey_benchmark.py fetch
    python benchmark/twokey_benchmark.py embed --workers 3
    python benchmark/twokey_benchmark.py eegnet --workers 3
    python benchmark/twokey_benchmark.py run

Nothing here can reach the arm: it reads files and writes benchmark/results/results.json.
"""
import argparse
import io
import json
import platform
import sys
import time
import tomllib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "UBM"), str(ROOT / "muse-mycobot-bci" / "src")]

FS, HOP = 256, 128                      # one Key 1 decision every 0.5 s
LENGTHS = (1.0, 2.0, 4.0)               # Key 1 window lengths in seconds; 2 s is the main one
MAIN = 2.0
TRIM = 2 * FS                           # windows this soon after a change of state are not scored
CONFIRM_S, COOLDOWN_S = 3.0, 3.0        # [two_key] confirm_window_s and [gate] cooldown_s of the live code
CUE_S = 2.5                             # calibration.CLENCH_LATENCY_S: a clench this soon after a cue is a hit
OPEN_PERCENTILE = 95                    # calibration.suggest_threshold: 95th percentile of eyes-open scores
SWEEP = (50, 60, 70, 80, 85, 90, 95, 97.5, 99, 99.5)  # other strictness settings, for the trade-off curves
DATA = ROOT / "datasets"
A_DIR, B_DIR = DATA / "heroic", DATA / "consumer_eeg"
A_URL = "https://zenodo.org/api/records/11493897/files/public_software_paper_data.zip/content"
B_URL = "https://ndownloader.figshare.com/files/58088461"
RESULTS = Path(__file__).resolve().parent / "results"
FEATURE_SYSTEMS = ("alpha", "bands_lr", "ubm_lr")  # one feature row per window, then a threshold or a linear head
SYSTEMS = (*FEATURE_SYSTEMS, "eegnet")              # EEGNet is trained on the filtered signal itself
BANDS = ((1, 4), (4, 8), (7.5, 13), (13, 30), (30, 44))
# Is the wearer's eye state "closed" (1), "open" (0) or not known (absent)?
# The archive files participant 12's four remote sessions a second time under sub005 (identical
# samples). sub005 has nothing else, so it is left out; load_a() fails on any other duplicate.
A_DUPLICATE = "sub005"
EYES = dict(closed=1, open=0, oddball=0, rest_closed=1, clench_closed=1, move_closed=1,
            blink_open=0, rest_open=0, move_open=0)
B_TASKS = dict(EB=("rest_closed", "blink_open", "rest_closed"), BT=("rest_closed", "clench_closed", "rest_closed"),
               MVO=("rest_open", "move_open", "rest_open"), MVC=("rest_closed", "move_closed", "rest_closed"))


# ---- data ------------------------------------------------------------------------------------

def fetch():
    """Download both archives once and unpack the Muse 2 files of dataset B."""
    for folder, url, name in ((A_DIR, A_URL, "data.zip"), (B_DIR, B_URL, "sourcedata.zip")):
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / name).exists():
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, folder / name)
    (B_DIR / "muse2").mkdir(exist_ok=True)
    with zipfile.ZipFile(B_DIR / "sourcedata.zip") as z:
        for name in z.namelist():
            target = B_DIR / "muse2" / Path(name).name
            if "acq-Muse2" in name and not target.exists():
                target.write_bytes(z.read(name))


def _heroic_session(z, name):
    a = np.loadtxt(io.TextIOWrapper(z.open(name), encoding="utf-8"), delimiter=",", skiprows=1)
    info = json.loads(z.read(name.replace("EEG.csv", "session_info.json")))
    t, marker = np.maximum.accumulate(a[:, 0]), a[:, 5]
    segments = []
    for entry in info["task_log"]:
        lo, hi = (int(v) for v in np.searchsorted(t, (entry["start"], entry["end"])))
        if entry["name"] == "eyes_closed_eyes_open":  # marker 3 = closed, 4 = open, one per second
            label = "closed" if (marker[lo:hi] == 3).sum() > (marker[lo:hi] == 4).sum() else "open"
        elif entry["name"].startswith("P300"):
            label = "oddball"
        else:
            continue
        if hi - lo > 10 * FS:
            segments.append((label, lo, hi))
    # Samples are taken as evenly spaced; where the app received nothing, windows are dropped.
    return a[:, 1:5], segments, np.flatnonzero(np.diff(t) > 0.25) + 1


def load_a():
    """HEROIC sessions as recordings; converted once to datasets/heroic/npz."""
    recs, folder, seen = [], A_DIR / "npz", {}
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(A_DIR / "data.zip") as z:
        names = sorted(n for n in z.namelist() if n.endswith("EEG.csv") and not n.startswith("__MACOSX"))
        for name in names:
            _, subject, place, session, _ = name.split("/")
            if subject == A_DUPLICATE:
                continue
            session = session.split("_")[0]
            rid = f"A_{subject}_{place}_{session}"
            file = folder / f"{rid}.npz"
            if not file.exists():
                eeg, segments, gaps = _heroic_session(z, name)
                np.savez_compressed(file, eeg=eeg, gaps=gaps, labels=[s[0] for s in segments],
                                    bounds=np.array([s[1:] for s in segments], int).reshape(-1, 2))
            with np.load(file) as f:
                segments = [(str(k), int(lo), int(hi)) for k, (lo, hi) in zip(f["labels"], f["bounds"])]
                recs.append(dict(id=rid, dataset="A", subject=f"A_{subject}", session=session, place=place,
                                 task="rest", eeg=f["eeg"], segments=segments, gaps=f["gaps"],
                                 cues=np.empty(0, int), mains=60.0))
            key = recs[-1]["eeg"][:5000].tobytes()
            if seen.setdefault(key, rid) != rid:
                raise ValueError(f"{rid} repeats the samples of {seen[key]}")
    return recs


def load_b():
    """Muse 2 recordings of Lee et al.: 1 min rest, 20 cued actions 3 s apart, 1 min rest."""
    import mne
    recs = []
    for path in sorted((B_DIR / "muse2").glob("*_acq-Muse2_eeg.edf")):
        subject, task = (part.split("-")[1] for part in path.name.split("_")[:2])
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        eeg = raw.get_data(picks=["TP9", "AF7", "AF8", "TP10"]).T
        if np.nanstd(eeg) < 1e-2:  # a header with units makes MNE return volts
            eeg = eeg * 1e6
        code = np.array([int(d[-2:]) for d in raw.annotations.description])
        at = np.round(raw.annotations.onset * FS).astype(int)
        if not (list(code[:2]) == [0, 1] and list(code[-2:]) == [3, 4] and (code[2:-2] == 2).all()):
            raise ValueError(f"{path.name}: unexpected events {code}")
        bounds = (at[0], at[1], at[-2], min(at[-1], len(eeg)))
        segments = [(label, int(bounds[i]), int(bounds[i + 1])) for i, label in enumerate(B_TASKS[task])]
        recs.append(dict(id=f"B_{subject}_{task}", dataset="B", subject=f"B_{subject}", session=task, place="lab",
                         task=task, eeg=eeg, segments=segments, gaps=np.empty(0, int), cues=at[2:-2], mains=60.0))
    return recs


# ---- windows and features --------------------------------------------------------------------

def window_table(rec, length):
    """Window ends (sample index), whether each window is usable, and its scored label ('' if none)."""
    size = int(length * FS)
    ends = np.arange(size, len(rec["eeg"]) + 1, HOP)
    starts = ends - size
    valid = np.ones(len(ends), bool)
    for gap in rec["gaps"]:
        valid &= ~((starts < gap) & (ends > gap))
    label = np.full(len(ends), "", dtype="U16")
    for name, lo, hi in rec["segments"]:
        label[(starts >= lo + TRIM) & (ends <= hi)] = name
    return ends, valid, label


def relative_alpha(windows):
    """The live Key 1 score (decoding/signal.py): 8-13 Hz over 4-30 Hz power, mean of TP9 and TP10."""
    f = np.fft.rfftfreq(windows.shape[-1], 1 / FS)
    power = np.abs(np.fft.rfft(windows[:, (0, 3)], axis=-1)) ** 2
    total = power[..., (f >= 4) & (f <= 30)].sum(-1)
    return (power[..., (f >= 8) & (f <= 13)].sum(-1) / np.maximum(total, 1e-12)).mean(1)


def raw_features(rec, length):
    from telekinetic.dsp import band_powers
    ends, valid, _ = window_table(rec, length)
    size = int(length * FS)
    windows = np.stack([rec["eeg"][e - size:e].T for e in ends])
    return dict(alpha=relative_alpha(windows), bands_lr=band_powers(windows, BANDS))


def embedding_file(rec, length, size="tiny"):
    return DATA / "twokey_embeddings" / f"{size}_{length:g}s" / f"{rec['id']}.npz"


def embed_recording(rec, length, size="tiny", threads=2, encoder=None):
    """Mean-pooled frozen Universal Brain tokens for every window; cached. Returns (n, width)."""
    from telekinetic import universal_brain as ub
    file = embedding_file(rec, length, size)
    ends, _, _ = window_table(rec, length)
    if file.exists():
        with np.load(file) as f:
            if len(f["x"]) == len(ends):
                return f["x"]
    encoder = encoder or ub.load_encoder(size, threads)
    where, x = ub.positions(), ub.prepare_signal(rec["eeg"])
    patches = int(length * 2)
    out = [ub.encode_tokens(encoder, ub.cut(x, part, patches), where).mean(axis=(1, 2))
           for part in np.array_split(ends, max(1, len(ends) // 64))]
    out = np.concatenate(out).astype(np.float32)
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, x=out)
    temporary.replace(file)
    return out


def _embed_share(args):
    share, workers, threads, size = args
    from telekinetic import universal_brain as ub
    encoder = ub.load_encoder(size, threads)
    recs = (load_a() + load_b())[share::workers]
    for length in LENGTHS:
        for rec in recs:
            embed_recording(rec, length, size, threads, encoder)
        print(f"worker {share}: {length:g} s done", flush=True)


def embed(workers=3, threads=2, size="tiny"):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_embed_share, [(i, workers, threads, size) for i in range(workers)]))


def encoder_ms(length, size="tiny", threads=1):
    """Median CPU milliseconds for one window through the encoder (after warm-up)."""
    from telekinetic import universal_brain as ub
    encoder, where = ub.load_encoder(size, threads), ub.positions()
    x = np.random.default_rng(0).standard_normal((1, 4, int(length * 200)))
    times = []
    for _ in range(25):
        began = time.perf_counter()
        ub.encode_tokens(encoder, x, where)
        times.append(1000 * (time.perf_counter() - began))
    return float(np.median(times[5:]))


def prepare(recs, length, size="tiny"):
    """Add the window table and the features of every system to each recording."""
    for rec in recs:
        rec["ends"], rec["valid"], rec["label"] = window_table(rec, length)
        rec["X"] = dict(raw_features(rec, length), ubm_lr=embed_recording(rec, length, size))
        rec["eyes"] = np.array([EYES.get(k, -1) for k in rec["label"]])
        rec["valid"] = rec["valid"] & np.isfinite(rec["X"]["bands_lr"]).all(1) & np.isfinite(rec["X"]["alpha"])
    return recs


# ---- Key 1: training and thresholds ----------------------------------------------------------

def _model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def train_rows(recs, kinds):
    """Indices (recording, window) of the usable training windows whose label is in `kinds`."""
    return [(i, np.flatnonzero(rec["valid"] & np.isin(rec["label"], kinds))) for i, rec in enumerate(recs)]


def fit_key1(train, kinds, group_of):
    """Train every Key 1 system and set its threshold like the live calibration does.

    The threshold is the 95th percentile of eyes-open scores. For the trained systems those
    scores are out-of-fold (whole groups held out), so the threshold is not set on fitted data.
    Returns {system: (score function of a feature matrix, threshold, eyes-open scores behind it)}.
    """
    from sklearn.model_selection import GroupKFold
    rows = train_rows(train, kinds)
    y = np.concatenate([train[i]["eyes"][r] for i, r in rows])
    groups = np.concatenate([group_of(train[i], r) for i, r in rows])
    if len(set(y)) < 2:
        return None
    fitted = {}
    for system in FEATURE_SYSTEMS:
        x = np.concatenate([train[i]["X"][system][r] for i, r in rows])
        if system == "alpha":
            fitted[system] = ((lambda v: np.asarray(v, float)), float(np.percentile(x[y == 0], OPEN_PERCENTILE)),
                              x[y == 0])
            continue
        out, folds = np.full(len(y), np.nan), min(5, len(set(groups)))
        if folds >= 2:
            for a, b in GroupKFold(folds).split(x, y, groups):
                if len(set(y[a])) == 2:
                    out[b] = _model().fit(x[a], y[a]).decision_function(x[b])
        model = _model().fit(x, y)
        held = out[(y == 0) & np.isfinite(out)]
        if len(held) < 20:  # too little held-out eyes-open data: fall back on the fitted scores
            held = model.decision_function(x[y == 0])
        fitted[system] = (model.decision_function, float(np.percentile(held, OPEN_PERCENTILE)), held)
    return fitted


def apply_key1(fitted, rec):
    """{system: (scores, threshold)} and, under "_open", the calibration scores the threshold came from."""
    out = {s: (score(rec["X"][s]), threshold) for s, (score, threshold, _) in fitted.items()}
    out["_open"] = {s: held for s, (_, _, held) in fitted.items()}
    return out


def _group(text):
    """The same number for the same name in every run (Python's own hash of text changes)."""
    import zlib
    return zlib.crc32(text.encode())


def by_session(rec, rows):
    return np.full(len(rows), _group(f"{rec['subject']}/{rec['session']}"))


def by_subject(rec, rows):
    return np.full(len(rows), _group(rec["subject"]))


def by_chunk(rec, rows):
    """Thirds of each segment of one recording, for a calibration made of a single recording."""
    out = np.zeros(len(rows), int)
    for k, (_, lo, hi) in enumerate(rec["segments"]):
        inside = (rec["ends"][rows] > lo) & (rec["ends"][rows] <= hi)
        out[inside] = 10 * k + np.minimum(3 * (rec["ends"][rows][inside] - lo) // max(hi - lo, 1), 2)
    return out


def protocols(a, b, eegnet=True):
    """{protocol: [(test recording, {system: (scores, threshold)})]} for the four train/test designs."""
    out = {"A_session": [], "A_subject": [], "B_calibrated": [], "A_to_B": []}
    rest = ("closed", "open")  # a calibration contains only the two rest states; the oddball task is unseen
    held = {}

    def both(fitted, rec, job, train, kinds, group_of):
        """The feature systems, and EEGNet from the networks the `eegnet` step trained for this design."""
        entry = apply_key1(fitted, rec)
        if eegnet:
            scores, threshold, calibration = eegnet_key1(job, train, kinds, group_of, rec, held)
            entry["eegnet"] = (scores, threshold)
            entry["_open"]["eegnet"] = calibration
        return entry

    for subject in sorted({r["subject"] for r in a}):
        mine = [r for r in a if r["subject"] == subject]
        rest_of = [r for r in a if r["subject"] != subject]
        others = fit_key1(rest_of, rest, by_subject)
        for rec in mine:
            out["A_subject"].append((rec, both(others, rec, f"A_subject__{subject}", rest_of, rest, by_subject)))
            own = [r for r in mine if r is not rec]
            fitted = fit_key1(own, rest, by_session) if own else None
            if fitted:
                out["A_session"].append((rec, both(fitted, rec, f"A_session__{rec['id']}", own, rest, by_session)))
    everyone = fit_key1(a, rest, by_subject)
    for subject in sorted({r["subject"] for r in b}):
        mine = {r["task"]: r for r in b if r["subject"] == subject}
        for rec in mine.values():
            out["A_to_B"].append((rec, both(everyone, rec, "A_to_B", a, rest, by_subject)))
        if "EB" in mine:  # the blink recording has both eye states: it is this person's calibration
            kinds = ("rest_closed", "blink_open")
            fitted = fit_key1([mine["EB"]], kinds, by_chunk)
            if fitted:
                out["B_calibrated"] += [(rec, both(fitted, rec, f"B_calibrated__{subject}", [mine["EB"]], kinds, by_chunk))
                                        for task, rec in mine.items() if task != "EB"]
    return out


# ---- Key 1: EEGNet ---------------------------------------------------------------------------
# The project's own decoder (telekinetic.decoders.EEGNetDecoder), as the live pipeline uses it: 1 s
# windows of the signal after a causal 1-40 Hz band-pass and mains notch, trained end to end. For a
# longer decision window its score is the mean over the 1 s windows inside, the way the live dialogue
# averages. So one set of networks per training set serves every window length.

EEGNET_DIR = DATA / "twokey_eegnet"
GROUPINGS = dict(A_subject="by_subject", A_session="by_session", A_to_B="by_subject", B_calibrated="by_chunk")


def eegnet_windows(rec):
    """Add the 1 s table of one recording: X1 (n, 4, 256), ends1, valid1, label1."""
    if "X1" not in rec:
        from scipy import signal
        from telekinetic.dsp import design
        clean = signal.sosfilt(design((1.0, 40.0), rec["mains"]), np.nan_to_num(rec["eeg"]), axis=0)
        rec["ends1"], valid, rec["label1"] = window_table(rec, 1.0)
        rec["X1"] = np.stack([clean[e - FS:e].T for e in rec["ends1"]]).astype(np.float32)
        rec["valid1"] = valid & np.isfinite(rec["X1"]).all(axis=(1, 2))
    return rec


def eegnet_jobs(a, b):
    """[(job, training ids, labels trained on, test ids)], one per training set of protocols()."""
    jobs, rest = [("A_to_B", [r["id"] for r in a], ("closed", "open"), [r["id"] for r in b])], ("closed", "open")
    for subject in sorted({r["subject"] for r in a}):
        mine = [r["id"] for r in a if r["subject"] == subject]
        jobs.append((f"A_subject__{subject}", [r["id"] for r in a if r["subject"] != subject], rest, mine))
        jobs += [(f"A_session__{rid}", [i for i in mine if i != rid], rest, [rid]) for rid in mine if len(mine) > 1]
    for subject in sorted({r["subject"] for r in b}):
        mine = {r["task"]: r["id"] for r in b if r["subject"] == subject}
        if "EB" in mine:
            jobs.append((f"B_calibrated__{subject}", [mine["EB"]], ("rest_closed", "blink_open"),
                         [i for task, i in mine.items() if task != "EB"]))
    return jobs


def _eegnet_file(job):
    import re
    return EEGNET_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "-", job) + ".npz")


def _eegnet_fit(x, y, threads):
    from telekinetic.decoders import EEGNetDecoder
    EEGNetDecoder.threads = threads
    return EEGNetDecoder().fit(dict(X_eeg=x), y, 2)


def _eegnet_score(model, x):
    """Log odds of eyes closed for every 1 s window."""
    parts = [model.predict(dict(X_eeg=x[i:i + 2048])) for i in range(0, len(x), 2048)]
    p = np.concatenate(parts) if parts else np.empty((0, 2))
    return (np.log(p[:, 1] + 1e-9) - np.log(p[:, 0] + 1e-9)).astype(np.float32)


def eegnet_train(job, train, kinds, group_of, test, threads=2):
    """Train on `train` as fit_key1 does (whole groups held out for the threshold scores) and
    return, per 1 s window: `oof_<id>` and `fit_<id>` for training recordings, `test_<id>` for tests.

    One network takes about 45 s of CPU here against well under a second for a logistic regression, so
    in the dataset A designs only the first of the five folds is held out for the threshold scores
    (two networks per training set, not six). Design B has one short recording: all its folds are run."""
    from sklearn.model_selection import GroupKFold
    rows = [np.flatnonzero(eegnet_windows(r)["valid1"] & np.isin(r["label1"], kinds)) for r in train]
    y = np.concatenate([np.array([EYES[k] for k in r["label1"][i]], int) for r, i in zip(train, rows)])
    out = dict(trained=np.array(len(set(y)) == 2))
    if not out["trained"]:
        return out
    groups = np.concatenate([group_of({**r, "ends": r["ends1"]}, i) for r, i in zip(train, rows)])
    x = np.concatenate([r["X1"][i] for r, i in zip(train, rows)])
    oof, folds = np.full(len(y), np.nan, np.float32), min(5, len(set(groups)))
    if folds >= 2:
        splits = list(GroupKFold(folds).split(x, y, groups))
        for a, b in splits if job.startswith("B_calibrated") else splits[:1]:
            if len(set(y[a])) == 2:
                oof[b] = _eegnet_score(_eegnet_fit(x[a], y[a], threads), x[b])
    model = _eegnet_fit(x, y, threads)
    fitted, at = _eegnet_score(model, x), np.cumsum([0, *map(len, rows)])
    for k, rec in enumerate(train):
        for name, values in (("oof", oof), ("fit", fitted)):
            full = np.full(len(rec["ends1"]), np.nan, np.float32)
            full[rows[k]] = values[at[k]:at[k + 1]]
            out[f"{name}_{rec['id']}"] = full
    for rec in test:
        out[f"test_{rec['id']}"] = _eegnet_score(model, eegnet_windows(rec)["X1"])
    return out


_RECS = {}


def _eegnet_job(args):
    job, train, kinds, test, threads = args
    file = _eegnet_file(job)
    if not file.exists():
        if not _RECS:  # once per worker process
            _RECS.update({r["id"]: r for r in load_a() + load_b()})
        grouping = globals()[GROUPINGS[job.split("__")[0]]]
        out = eegnet_train(job, [_RECS[i] for i in train], kinds, grouping, [_RECS[i] for i in test], threads)
        file.parent.mkdir(parents=True, exist_ok=True)
        temporary = file.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **out)
        temporary.replace(file)
    return job


def eegnet(workers=3, threads=2):
    """Train every EEGNet the four designs need; results are cached per training set."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = eegnet_jobs(load_a(), load_b())
    jobs.sort(key=lambda j: ("B_calibrated", "A_to_B", "A_subject", "A_session").index(j[0].split("__")[0]))
    started = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for n, job in enumerate(pool.map(_eegnet_job, [(*j, threads) for j in jobs], chunksize=1), 1):
            print(f"{n}/{len(jobs)} {job} ({time.perf_counter() - started:.0f} s)", flush=True)


def _inside(rec):
    """For every window of the current length: the rows of the 1 s windows inside it."""
    steps = np.arange(0, (rec["ends"][0] - FS) // HOP + 1) if len(rec["ends"]) else np.arange(1)
    return ((rec["ends"] - FS) // HOP)[:, None] - steps[None, :]


def eegnet_key1(job, train, kinds, group_of, rec, cache):
    """(scores, threshold, eyes-open scores behind the threshold) of EEGNet for one test recording
    at the current window length. `cache` keeps the threshold of a training set between calls."""
    with np.load(_eegnet_file(job)) as f:
        scores = f[f"test_{rec['id']}"][_inside(rec)].mean(1)
        key = (job, len(rec["ends"]) and int(rec["ends"][0]))
        if key not in cache:
            held, fitted = [], []
            for r in train:
                rows = np.flatnonzero(r["valid"] & np.isin(r["label"], kinds) & (r["eyes"] == 0))
                inside = _inside(r)[rows]
                held.append(f[f"oof_{r['id']}"][inside].mean(1))
                fitted.append(f[f"fit_{r['id']}"][inside].mean(1))
            held, fitted = np.concatenate(held), np.concatenate(fitted)
            held = held[np.isfinite(held)]
            if len(held) < 20:  # as fit_key1: too little held-out eyes-open data
                held = fitted[np.isfinite(fitted)]
            cache[key] = (float(np.percentile(held, OPEN_PERCENTILE)), held)
    return scores, *cache[key]


# ---- scoring ---------------------------------------------------------------------------------

def auc(scores, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None


def proposals(rec, scores, threshold):
    """Times (sample index) at which the live rule would accept Key 1.

    As control/gate.py: the first positive window after a negative one, at least COOLDOWN_S
    after the previous accepted request. An unusable window counts as negative.
    """
    positive = (scores >= threshold) & rec["valid"]
    out, last, before = [], -np.inf, False
    for end, now in zip(rec["ends"], positive):
        if now and not before and end - last >= COOLDOWN_S * FS:
            out.append(int(end))
            last = end
        before = bool(now)
    return np.array(out, int)


def window_scores(rec, scores, threshold):
    """Window-level counts on the scored windows of one recording."""
    use = rec["valid"] & (rec["eyes"] >= 0)
    y, positive = rec["eyes"][use], scores[use] >= threshold
    return dict(y=y, s=scores[use], tp=int((positive & (y == 1)).sum()), fn=int((~positive & (y == 1)).sum()),
                fp=int((positive & (y == 0)).sum()), tn=int((~positive & (y == 0)).sum()))


def key1_summary(pairs, system):
    """Per participant: AUROC, sensitivity, false-positive rate, balanced accuracy,
    false proposals per eyes-open minute (all, and per kind of segment) and detection delay."""
    rows = {}
    for subject in sorted({rec["subject"] for rec, _ in pairs}):
        mine = [(rec, out[system]) for rec, out in pairs if rec["subject"] == subject]
        counts = [window_scores(rec, *o) for rec, o in mine]
        tp, fn, fp, tn = (sum(c[k] for c in counts) for k in ("tp", "fn", "fp", "tn"))
        if not (tp + fn and fp + tn):
            continue
        # A: one model per held-out session, so AUROC is taken per session and averaged.
        # B: one model per participant and most recordings hold a single eye state, so the
        # participant's test recordings are pooled (this includes shifts between recordings).
        if mine[0][0]["dataset"] == "B":
            areas = [auc(np.concatenate([c["s"] for c in counts]), np.concatenate([c["y"] for c in counts]))]
        else:
            areas = [auc(c["s"], c["y"]) for c in counts if len(set(c["y"])) == 2]
        false, minutes, delays, found = {}, {}, [], []
        for rec, (scores, threshold) in mine:
            asked = proposals(rec, scores, threshold)
            positive = (scores >= threshold) & rec["valid"]
            for kind, lo, hi in rec["segments"]:
                if EYES.get(kind) == 0:
                    false[kind] = false.get(kind, 0) + int(((asked > lo) & (asked <= hi)).sum())
                    minutes[kind] = minutes.get(kind, 0) + (hi - lo) / FS / 60
                elif kind == "closed":  # a cued change to eyes closed: how soon is it seen?
                    first = rec["ends"][positive & (rec["ends"] > lo) & (rec["ends"] <= hi)]
                    found.append(bool(len(first)) and (first[0] - lo) / FS <= 10)
                    if len(first):
                        delays.append((first[0] - lo) / FS)
        sensitivity, false_rate = tp / (tp + fn), fp / (fp + tn)
        rows[subject] = dict(
            auroc=float(np.mean(areas)) if areas else None, sensitivity=sensitivity, false_positive_rate=false_rate,
            balanced_accuracy=(sensitivity + 1 - false_rate) / 2,
            false_per_min=sum(false.values()) / sum(minutes.values()) if minutes else None,
            false_per_min_by={k: false[k] / minutes[k] for k in false},
            detected_10s=float(np.mean(found)) if found else None,
            delay_s=float(np.median(delays)) if delays else None)
    return rows


def clench_onsets(rec, config):
    """Onsets (sample index) of the live jaw-clench detector run over the whole recording."""
    from muse_mycobot.acquisition.stream import SampleChunk
    from muse_mycobot.decoding.clench import ClenchDetector
    detector = ClenchDetector(sample_rate_hz=FS, **{**config, "mains_hz": rec["mains"]})
    t = np.arange(len(rec["eeg"])) / FS
    onsets = []
    for lo in range(0, len(t), 32):  # 125 ms chunks, as a live stream delivers them
        onsets += detector.push(SampleChunk(t[lo:lo + 32], rec["eeg"][lo:lo + 32].T))
    return np.round(np.array(onsets) * FS).astype(int)


def cue_hits(onsets, cues):
    """For every cue, whether an onset falls in the CUE_S after it; and the onsets no cue explains."""
    hit, used = [], np.zeros(len(onsets), bool)
    for cue in cues:
        inside = (onsets >= cue) & (onsets <= cue + CUE_S * FS)
        hit.append(bool(inside.any()))
        used |= inside
    return np.array(hit, bool), onsets[~used]


def muscle_band_floor(rec):
    """Median 25-100 Hz power (uV^2) of the first rest minute, the larger of TP9 and TP10:
    how much noise a clench has to rise above."""
    from scipy import signal
    lo, hi = rec["segments"][0][1:]
    sos = signal.butter(4, (25, 100), "bandpass", fs=FS, output="sos")
    y = signal.sosfiltfilt(sos, rec["eeg"][:, (0, 3)], axis=0)[lo + TRIM:hi] ** 2
    return float(np.median(y[:len(y) // 64 * 64].reshape(-1, 64, 2).mean(1), axis=0).max())


def key2_summary(b, config):
    """Per participant: clenches found per cue, and clench detections where none was asked for."""
    rows = {}
    for rec in b:
        rec["clench"] = clench_onsets(rec, config)
        row = rows.setdefault(rec["subject"], dict(cues=0, hits=0, false={}, minutes={}, delay=[]))
        cues = rec["cues"] if rec["task"] == "BT" else np.empty(0, int)
        hit, extra = cue_hits(rec["clench"], cues)
        row["cues"] += len(cues)
        row["hits"] += int(hit.sum())
        if rec["task"] == "BT":
            row["floor_uv2"] = muscle_band_floor(rec)
        row["delay"] += [float((rec["clench"][rec["clench"] >= c][0] - c) / FS) for c, h in zip(cues, hit) if h]
        for kind, lo, hi in rec["segments"]:
            name = f"{rec['task']}:{kind}"
            row["false"][name] = row["false"].get(name, 0) + int(((extra > lo) & (extra <= hi)).sum())
            row["minutes"][name] = row["minutes"].get(name, 0) + (hi - lo) / FS / 60
    for row in rows.values():
        row["sensitivity"] = row["hits"] / row["cues"] if row["cues"] else None
        row["false_per_min"] = sum(row["false"].values()) / sum(row["minutes"].values())
        row["false_per_min_by"] = {k: row["false"][k] / row["minutes"][k] for k in row["false"]}
        row["delay_s"] = float(np.median(row.pop("delay"))) if row["delay"] else None
    return rows


def activations(rec, scores, threshold, mode):
    """Sample indices at which the arm would be commanded.

    key2      every clench onset (no Key 1)
    key1      every accepted Key 1 request (condition A of the live code: no Key 2)
    two_key   a clench onset within CONFIRM_S after a positive Key 1 window. The live code
              accepts Key 1 once per eye closure; here every positive window re-arms it, because
              in dataset B the eyes stay closed through twenty clenches.
    """
    if mode == "key2":
        return rec["clench"]
    if mode == "key1":
        return proposals(rec, scores, threshold)
    armed = rec["ends"][(scores >= threshold) & rec["valid"]]
    return np.array([c for c in rec["clench"] if ((armed <= c) & (armed > c - CONFIRM_S * FS)).any()], int)


def twokey_summary(pairs, system, mode):
    """Per participant: commands carried out (cued clench with the eyes closed) and false
    activations per minute, split by what the wearer was doing."""
    rows = {}
    for rec, out in pairs:
        row = rows.setdefault(rec["subject"], dict(cues=0, hits=0, false={}, minutes={}))
        fired = activations(rec, *out[system], mode)
        cues = rec["cues"] if rec["task"] == "BT" else np.empty(0, int)
        if mode == "key1":  # Key 1 alone answers the eye state, not the clench cues
            cues = np.empty(0, int)
        hit, extra = cue_hits(fired, cues)
        row["cues"] += len(cues)
        row["hits"] += int(hit.sum())
        for kind, lo, hi in rec["segments"]:
            name = f"{rec['task']}:{kind}"
            row["false"][name] = row["false"].get(name, 0) + int(((extra > lo) & (extra <= hi)).sum())
            row["minutes"][name] = row["minutes"].get(name, 0) + (hi - lo) / FS / 60
    for row in rows.values():
        eyes_open = [k for k in row["false"] if EYES[k.split(":")[1]] == 0]
        row["success"] = row["hits"] / row["cues"] if row["cues"] else None
        row["false_per_min"] = sum(row["false"].values()) / sum(row["minutes"].values())
        still = [k for k in eyes_open if "move" not in k]  # the live IMU veto would cover head turns
        for name, kinds in (("false_per_min_open", eyes_open), ("false_per_min_open_still", still)):
            row[name] = (sum(row["false"][k] for k in kinds) / sum(row["minutes"][k] for k in kinds) if kinds else None)
        row["false_per_min_by"] = {k: row["false"][k] / row["minutes"][k] for k in row["false"]}
    return rows


def sweep(pairs):
    """The two-key scores at other strictness settings of Key 1.

    The threshold is the given percentile of the same eyes-open calibration scores, so every
    point is a setting a calibration could have chosen. {system: {percentile: {participant: row}}}
    """
    out = {}
    for system in SYSTEMS:
        out[system] = {}
        for percentile in SWEEP:
            moved = [(rec, {system: (o[system][0], float(np.percentile(o["_open"][system], percentile)))})
                     for rec, o in pairs]
            rows = twokey_summary(moved, system, "two_key")
            out[system][f"{percentile:g}"] = {who: {k: row[k] for k in ("success", "false_per_min_open",
                                                                        "false_per_min_open_still", "false_per_min")}
                                              for who, row in rows.items()}
    return out


# ---- run -------------------------------------------------------------------------------------

def environment():
    import importlib.metadata as meta
    import os
    info = dict(platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(),
                python=platform.python_version())
    for package in ("numpy", "scipy", "scikit-learn", "torch", "mne", "universal-brain", "braindecode"):
        try:
            info[package] = meta.version(package)
        except meta.PackageNotFoundError:
            info[package] = None
    return info


def describe(a, b):
    def minutes(recs, kinds):
        return sum((hi - lo) / FS / 60 for r in recs for k, lo, hi in r["segments"] if k in kinds)
    return dict(
        A=dict(participants=len({r["subject"] for r in a}), sessions=len(a),
               in_lab=sum(r["place"] == "in_lab" for r in a),
               sessions_with_gaps=sum(len(r["gaps"]) > 0 for r in a),
               minutes_closed=minutes(a, ("closed",)), minutes_open=minutes(a, ("open",)),
               minutes_oddball=minutes(a, ("oddball",)), minutes_total=sum(len(r["eeg"]) for r in a) / FS / 60),
        B=dict(participants=len({r["subject"] for r in b}), recordings=len(b),
               per_task={t: sum(r["task"] == t for r in b) for t in B_TASKS},
               cues=int(sum(len(r["cues"]) for r in b if r["task"] == "BT")),
               minutes_total=sum(len(r["eeg"]) for r in b) / FS / 60))


def run(lengths=LENGTHS, size="tiny", name="results"):
    with open(ROOT / "muse-mycobot-bci" / "configs" / "dry_run.toml", "rb") as stream:
        clench = tomllib.load(stream)["clench"]
    a, b = load_a(), load_b()
    result = dict(environment=environment(), data=describe(a, b), clench_config=clench,
                  settings=dict(hop_s=HOP / FS, trim_s=TRIM / FS, confirm_s=CONFIRM_S, cooldown_s=COOLDOWN_S,
                                cue_s=CUE_S, open_percentile=OPEN_PERCENTILE, encoder=size, logreg_c=0.1,
                                eegnet=dict(window_s=1.0, band_hz=(1.0, 40.0), epochs=60, max_steps=2000, batch=32,
                                            optimiser="AdamW, lr 2e-3, weight decay 1e-2")),
                  key2=key2_summary(b, clench), key1={}, twokey={}, sweep={}, encoder_ms={})
    for length in lengths:
        prepare(a, length, size), prepare(b, length, size)
        key = f"{length:g}"
        designs = protocols(a, b)
        result["encoder_ms"][key] = encoder_ms(length, size)
        result["key1"][key] = {p: {s: key1_summary(pairs, s) for s in SYSTEMS} for p, pairs in designs.items()}
        result["twokey"][key] = {
            p: dict({s: twokey_summary(designs[p], s, "two_key") for s in SYSTEMS},
                    key2_only=twokey_summary(designs[p], "alpha", "key2"),
                    **{f"{s}_key1_only": twokey_summary(designs[p], s, "key1") for s in SYSTEMS})
            for p in ("B_calibrated", "A_to_B")}
        result["sweep"][key] = {p: sweep(designs[p]) for p in ("B_calibrated", "A_to_B")}
        print(f"{key} s windows done", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("fetch", "embed", "eegnet", "run"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.step == "fetch":
        fetch()
    elif a.step == "embed":
        embed(a.workers, a.threads)
    elif a.step == "eegnet":
        eegnet(a.workers, a.threads)
    else:
        run()
        print("saved", RESULTS / "results.json")


if __name__ == "__main__":
    main()
