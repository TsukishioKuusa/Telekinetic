"""Step 2: how well do universal-brain embeddings separate the wearer's states?

Windows are cut from one cued raw recording (muse-mycobot `record`) and labelled
from the cues:
  open    - the 30 s rest phase (eyes open, natural blinks included)
  closed  - the 15 s eyes-closed phase, from 1 s after its cue
  blink   - from a "blink 2" or "blink 3" cue (the blinks come within ~1.5 s)
  clench  - from a "clench" or "clench hold" cue
Three feature sets are compared with the same classifier and the same grouped
cross-validation (windows overlapping in time share a group, so no fold tests on
samples it trained on):
  alpha   - the alpha score the arm control uses now (8-13 Hz / 4-30 Hz, TP9+TP10)
  bands   - log power of 5 bands x 4 channels
  ub      - universal-brain tokens, mean per channel, 4 x 192 numbers
One recording is little data: read the numbers as a first look, not a result.
"""

import sys
import warnings

import numpy as np
import torch
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from muse_raw import FS, load, segments
import realtime_prep
from universal_brain import load_encoder, load_processor

warnings.filterwarnings("ignore")
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 75)]


def windows(cues, end_s, duration, hop=0.25):
    """(start, label, group) for each window that fits inside its labelled phase."""
    out = []
    group = 0
    for label, a, b in segments(cues, end_s):
        if label == "rest":
            spans, name = [(a, b)], "open"
        elif label == "eyes_closed":
            spans, name = [(a + 1.0, b)], "closed"
        elif label in ("blink2", "blink3"):
            spans, name = [(a - 0.25, a + 0.5 + duration)], "blink"
        elif label in ("clench", "clench_hold"):
            spans, name = [(a - 0.25, a + 0.5 + duration)], "clench"
        else:
            continue
        for s0, s1 in spans:
            starts = np.arange(s0, min(s1, end_s) - duration + 1e-9, hop)
            if name in ("open", "closed"):
                # blocks of 5 s: windows in one block share a group
                for s in starts:
                    out.append((s, name, f"{name}-{group}-{int((s - s0) // 5)}"))
            else:
                for s in starts:  # one cue = one group
                    out.append((s, name, f"{name}-{group}"))
            group += 1
    return out


def band_features(uv, starts, duration):
    feats, alpha = [], []
    n = int(duration * FS)
    for s in starts:
        seg = uv[:, int(s * FS):int(s * FS) + n]
        f, p = welch(seg, fs=FS, nperseg=min(n, 256))
        bp = np.stack([p[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in BANDS], 1)
        feats.append(np.log(bp + 1e-12).ravel())
        tp = p[[0, 3]]
        a = tp[:, (f >= 8) & (f <= 13)].sum(1) / tp[:, (f >= 4) & (f <= 30)].sum(1)
        alpha.append([a.mean()])
    return np.array(feats), np.array(alpha)


def ub_features(processor, encoder, raw, starts, duration):
    out = []
    for i in range(0, len(starts), 64):
        inputs = processor(raw, starts=list(starts[i:i + 64]), duration=duration)
        with torch.no_grad():
            tokens = encoder(**inputs)  # (n, channels * patches, dim), channel-major
        n, _, dim = tokens.shape
        per_channel = tokens.reshape(n, 4, -1, dim).mean(2)
        out.append(per_channel.reshape(n, -1).numpy())
    return np.concatenate(out)


def ub_realtime(encoder, positions, prepared, starts, duration):
    x = torch.from_numpy(realtime_prep.windows(*prepared, starts, duration))
    with torch.no_grad():
        tokens = encoder(x=x, channel_positions=positions.expand(len(x), -1, -1))
    n, _, dim = tokens.shape
    return tokens.reshape(n, 4, -1, dim).mean(2).reshape(n, -1).numpy()


def evaluate(X, y, groups, classes, name):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    pred = np.empty(len(y), dtype=object)
    prob = np.zeros((len(y), len(classes)))
    folds = GroupKFold(n_splits=min(5, len(set(groups))))
    for train, test in folds.split(X, y, groups):
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
        prob[np.ix_(test, [classes.index(c) for c in model.classes_])] = \
            model.predict_proba(X[test])
    bal = balanced_accuracy_score(y, pred)
    line = f"  {name:6s} balanced accuracy {bal:.2f}"
    if len(classes) == 2:
        line += f", AUC {roc_auc_score(y == classes[1], prob[:, 1]):.2f}"
    print(line)
    return confusion_matrix(y, pred, labels=classes)


def main():
    csv = sys.argv[1]
    size = sys.argv[2] if len(sys.argv) > 2 else "tiny"
    raw, t, cues = load(csv)
    uv = raw.get_data() * 1e6
    processor = load_processor(size, device="eeg")
    encoder = load_encoder(size, device="eeg", progress=False).eval()
    positions = processor(raw, starts=[0.0], duration=1.0)["channel_positions"][:1]
    rest = next((a, b) for lab, a, b in segments(cues, t[-1]) if lab == "rest")
    prepared = realtime_prep.prepare(uv, rest)

    for duration in (2.0, 8.0, 1.0):
        items = windows(cues, t[-1], duration)
        starts = np.array([s for s, _, _ in items])
        labels = np.array([lab for _, lab, _ in items])
        groups = np.array([g for _, _, g in items])
        bands, alpha = band_features(uv, starts, duration)
        ub = ub_features(processor, encoder, raw, starts, duration)
        ub_rt = ub_realtime(encoder, positions, prepared, starts, duration)
        tasks = [("open vs closed (key 1)", ["open", "closed"])]
        if duration <= 2:
            tasks.append(("4 states", ["open", "closed", "blink", "clench"]))
        for task, classes in tasks:
            keep = np.isin(labels, classes)
            counts = {c: int((labels[keep] == c).sum()) for c in classes}
            print(f"\n{duration:g}s windows, {task}: {counts}")
            for name, X in (("alpha", alpha), ("bands", bands), ("ub", ub), ("ub-rt", ub_rt)):
                cm = evaluate(X[keep], labels[keep], groups[keep], classes, name)
                if len(classes) > 2:
                    print("        confusion (rows true " + "/".join(classes) + "):",
                          cm.tolist())


if __name__ == "__main__":
    main()
