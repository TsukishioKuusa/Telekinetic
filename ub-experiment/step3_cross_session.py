"""Step 3: train on one recording, test on another (headband put on again).

Same windows, labels and features as step 2, 2 s windows. Each recording is
preprocessed on its own, as a live session would be: causal filters, and scaling
from that recording's own rest phase (the first 30 s of a session).
"-norm" variants also subtract the recording's mean rest-phase features, a cheap
per-session calibration that needs no labels beyond "sit still first".
"""

import sys
import warnings

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import realtime_prep
from muse_raw import load, segments
from step2_compare import band_features, ub_realtime, windows
from universal_brain import load_encoder, load_processor

warnings.filterwarnings("ignore")
DURATION = 2.0


def features(path, encoder, processor):
    raw, t, cues = load(path)
    uv = raw.get_data() * 1e6
    rest = next((a, b) for lab, a, b in segments(cues, t[-1]) if lab == "rest")
    prepared = realtime_prep.prepare(uv, rest)
    positions = processor(raw, starts=[0.0], duration=1.0)["channel_positions"][:1]
    items = windows(cues, t[-1], DURATION)
    starts = np.array([s for s, _, _ in items])
    labels = np.array([lab for _, lab, _ in items])
    bands, alpha = band_features(uv, starts, DURATION)
    ub = ub_realtime(encoder, positions, prepared, starts, DURATION)
    feats = {"alpha": alpha, "bands": bands, "ub": ub}
    is_rest = labels == "open"
    for name in ("bands", "ub"):
        feats[name + "-norm"] = feats[name] - feats[name][is_rest].mean(0)
    return feats, labels


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    size = sys.argv[3] if len(sys.argv) > 3 else "tiny"
    processor = load_processor(size, device="eeg")
    encoder = load_encoder(size, device="eeg", progress=False).eval()
    data = {p: features(p, encoder, processor) for p in (a_path, b_path)}
    tasks = [("open vs closed (key 1)", ["open", "closed"]),
             ("4 states", ["open", "closed", "blink", "clench"])]
    for train_p, test_p in ((a_path, b_path), (b_path, a_path)):
        (ftr, ytr), (fte, yte) = data[train_p], data[test_p]
        print(f"\ntrain {train_p.split('/')[-1]} -> test {test_p.split('/')[-1]}")
        for task, classes in tasks:
            ktr, kte = np.isin(ytr, classes), np.isin(yte, classes)
            print(f"  {task}:")
            for name in ("alpha", "bands", "bands-norm", "ub", "ub-norm"):
                if name == "alpha" and len(classes) > 2:
                    continue
                model = make_pipeline(StandardScaler(),
                                      LogisticRegression(C=0.1, max_iter=2000))
                model.fit(ftr[name][ktr], ytr[ktr])
                pred = model.predict(fte[name][kte])
                bal = balanced_accuracy_score(yte[kte], pred)
                cm = confusion_matrix(yte[kte], pred, labels=classes).tolist()
                print(f"    {name:10s} {bal:.2f}  confusion {cm}")


if __name__ == "__main__":
    main()
