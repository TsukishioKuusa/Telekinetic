"""Meta's Universal Brain Model as a frozen feature extractor, scored like the other decoders.

    raw EEG -> 0.1-75 Hz, notch 50/60 -> 200 Hz -> robust scaling -> frozen encoder
            -> one vector per electrode (mean over time) -> shrinkage LDA -> rest/left/right

Two steps, because the encoder needs packages the rest of the project does not:
  python -m telekinetic.universal_brain embed --size tiny     (environment with universal-brain)
  python -m telekinetic.universal_brain score --size tiny     (normal environment)

Windows, folds and scoring are those of benchmark.py, so the numbers compare directly with
results/public_benchmark.md. Weights: CC BY-NC 4.0 (non-commercial), in models/_universal_brain.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import signal

from . import CHANNELS, FS, ROOT
from .decoders import LdaDecoder
from .dsp import band_powers

UB_FS, PATCH = 200, 100              # one token = 0.5 s of one electrode
MAX_PATCHES = 8                      # up to 4 s of context, the length of one scored guess
BANDS = {"native": (0.1, 75.0), "eegnet": (1.0, 40.0)}  # as pretrained / what EEGNet sees
WEIGHTS = ROOT / "models" / "_universal_brain"


def positions():
    """(4, 3) electrode positions in MNI305 metres, the frame the model was pretrained with."""
    import warnings
    import mne
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the montage was renamed in recent MNE versions
        montage = mne.channels.make_standard_montage("standard_1005")
    info = mne.create_info(list(CHANNELS), FS, "eeg").set_montage(montage)
    head = np.array([c["loc"][:3] for c in info["chs"]])
    trans = mne.read_trans(Path(mne.__file__).parent / "data" / "fsaverage" / "fsaverage-trans.fif")
    return mne.transforms.apply_trans(trans["trans"], head)


def _bridge(eeg):
    """Interpolate missing samples of every channel."""
    x = np.array(eeg, float)
    index = np.arange(len(x))
    for c in range(x.shape[1]):
        good = np.isfinite(x[:, c])
        x[:, c] = np.interp(index, index[good], x[good, c])
    return x


def package_signal(eeg, size):
    """Like prepare_signal, but with the package's own preprocessing, exactly as pretrained.

    Its filters are zero-phase and the high-pass is 33 s long, so every sample also contains a
    little of the following ~16 s, across cue blocks and folds. Offline use only.
    """
    import mne
    from universal_brain import load_processor
    info = mne.create_info(list(CHANNELS), FS, "eeg")
    raw = mne.io.RawArray(_bridge(eeg).T * 1e-6, info, verbose="ERROR").set_montage("standard_1005")
    return load_processor(fetch(size), device="eeg")(raw)["x"][0].numpy().T.astype(float)


def prepare_signal(eeg, band="native"):
    """(n, 4) raw microvolts at 256 Hz, NaN where missing -> (m, 4) model input at 200 Hz.

    The filters are causal, so the same processing is possible live. The scale (median and
    interquartile range) comes from the whole recording and uses no labels.
    """
    x = _bridge(eeg)
    sos = np.vstack([signal.tf2sos(*signal.iirnotch(f, 30, fs=FS)) for f in (50, 60)]
                    + [signal.butter(2, BANDS[band], "bandpass", fs=FS, output="sos")])
    x, _ = signal.sosfilt(sos, x, axis=0, zi=signal.sosfilt_zi(sos)[:, :, None] * x[0])
    x = signal.resample_poly(x, 25, 32, axis=0)
    low, middle, high = np.percentile(x, (25, 50, 75), axis=0)
    return np.clip((x - middle) / np.maximum(high - low, 1e-6), -20, 20)


def context_patches(timestamps, block, most=MAX_PATCHES, hop=0.5):
    """How many 0.5 s patches each window may look back on.

    A window (1 s, one every `hop` seconds) grows backwards only over the directly preceding windows
    of the same cue block. It never reaches into another block, which may be in the other
    fold or have another label, nor across lost data.
    """
    windows = np.zeros(len(block), int)  # unbroken windows of this block before each one
    for i in range(1, len(block)):
        if block[i] == block[i - 1] and abs(timestamps[i] - timestamps[i - 1] - hop) < 0.01:
            windows[i] = windows[i - 1] + 1
    return np.minimum(2 + np.floor(windows * hop * 2 + 1e-6).astype(int), most)


def look_back(features, patches, hop=0.5):
    """Average the features of the 1 s windows that lie inside each window's context."""
    count = np.floor((np.asarray(patches) / 2 - 1) / hop + 1e-6).astype(int) + 1
    return np.stack([features[i - n + 1:i + 1].mean(axis=0) for i, n in enumerate(count)])


def simple_features(raw, imu):
    """Band powers (plain Muse baseline) and eye, muscle and movement features (control)."""
    return dict(X_muse=band_powers(raw, ((1, 4), (4, 8), (7.5, 13), (13, 30), (30, 44))),
                X_artifact=np.hstack((band_powers(raw, ((1, 4), (65, 95))), imu.mean(axis=2),
                                      np.log10(imu.std(axis=2) + 1e-4))))


def cut(x, ends, patches):
    """Model-rate samples (len(ends), 4, patches * 100) that end at the 256 Hz indices `ends`."""
    stops = np.floor(np.asarray(ends) * UB_FS / FS).astype(int)
    return np.stack([x[s - patches * PATCH:s].T for s in stops])


def fetch(size):
    """Folder of the weights, downloaded from Hugging Face on first use."""
    if not (WEIGHTS / size / "model.safetensors").exists():
        from huggingface_hub import snapshot_download
        snapshot_download(f"facebook/universal-brain-{size}", local_dir=WEIGHTS / size)
    return WEIGHTS / size


def load_encoder(size, threads):
    import torch
    from universal_brain import load_encoder as load
    torch.set_num_threads(threads)
    return load(fetch(size), device="eeg", progress=False).eval().requires_grad_(False)


def encode_tokens(encoder, x, where):
    """(n, 4, samples) -> (n, 4, patches, width).

    The encoder returns tokens channel by channel, each in time order; checked against the real
    weights in tests/test_ablation.py.
    """
    import torch
    x = torch.tensor(x, dtype=torch.float32)
    where = torch.tensor(where, dtype=torch.float32).expand(len(x), -1, -1)
    with torch.inference_mode():
        tokens = encoder(x=x, channel_positions=where)
    return tokens.unflatten(1, (4, x.shape[-1] // PATCH)).numpy()


def encode(encoder, x, where):
    """(n, 4, samples) -> (n, 4, width): tokens averaged over time, electrodes kept apart."""
    return encode_tokens(encoder, x, where).mean(axis=2)


def folder(size, band, most):
    from .public_data import FOLDER
    return FOLDER / "universal_brain" / f"{size}_{band}_{most / 2:g}s"


def embed(size, band, most, threads, share=(0, 1)):
    """Embed the recordings (every share[1]-th one from share[0]); finished ones are kept."""
    from .protocol import load_recording
    from .public_data import FOLDER, prepare
    target = folder(size, band, most)
    target.mkdir(parents=True, exist_ok=True)
    todo = [p for p in prepare()[share[0]::share[1]] if not (target / f"{p.stem}.npy").exists()]
    if not todo:
        return
    encoder, where = load_encoder(size, threads), positions()
    for path in todo:
        began = time.perf_counter()
        rec = load_recording(path)
        with np.load(FOLDER / "windows" / path.name) as f:
            stamps, block = f["timestamps"], f["block"]
        ends = np.searchsorted(rec["eeg_t"], stamps - 1e-6) + 1
        x, patches = prepare_signal(rec["eeg"], band), context_patches(stamps, block, most)
        out = None
        for n in np.unique(patches):
            for part in np.array_split(np.flatnonzero(patches == n), max(1, (patches == n).sum() // 64)):
                vectors = encode(encoder, cut(x, ends[part], n), where)
                if out is None:
                    out = np.empty((len(block), *vectors.shape[1:]), np.float32)
                out[part] = vectors
        temporary = target / (path.stem + ".tmp.npy")
        np.save(temporary, out)
        temporary.replace(target / f"{path.stem}.npy")
        print(f"{path.stem} {out.shape} {time.perf_counter() - began:.0f} s", flush=True)


class EmbeddingLda(LdaDecoder):
    name = "universal_brain"

    @staticmethod
    def features(data):
        return data["X_emb"].reshape(len(data["X_emb"]), -1)


def _look_back(features, timestamps, block, most=MAX_PATCHES):
    """Average simple features over the same context the encoder gets."""
    return look_back(features, context_patches(timestamps, block, most))


def load_features(path, size, band, most):
    """One recording: labels, blocks, gate status, embeddings, and context-matched controls."""
    from .public_data import FOLDER
    with np.load(FOLDER / "windows" / path.name) as f:
        data = {k: f[k] for k in ("ok", "y_label", "timestamps", "block")}
        raw, imu = f["X_raw"], f["X_imu"]

    def look(x):
        return _look_back(x, data["timestamps"], data["block"], most)

    data["X_emb"] = np.load(folder(size, band, most) / f"{path.stem}.npy", allow_pickle=False)
    data.update({k: look(v) for k, v in simple_features(raw, imu).items()})
    return data


def _probs(data, train, test, key):
    fake = dict(X_emb=data[key][train]), data["y_label"][train]
    return EmbeddingLda().fit(*fake, 3).predict(dict(X_emb=data[key][test]))


KEYS = {"Universal Brain + LDA": "X_emb", "Baseline Muse, cùng ngữ cảnh": "X_muse",
        "Đối chứng, cùng ngữ cảnh": "X_artifact"}


def score(size, band, most):
    """Same folds and segments as benchmark.py. The embedding uses the gates, like EEGNet."""
    from .benchmark import SEGMENT
    from .public_data import prepare
    from .training import assign_folds, segment_score, summarise
    paths = prepare()
    parts = [load_features(p, size, band, most) for p in paths]
    within = {}
    for path, data in zip(paths, parts):
        folds = assign_folds(data) if len(set(data["y_label"])) == 3 else None
        if folds is None:
            continue
        within[path.stem] = {}
        for title, key in KEYS.items():
            gated, probs = key == "X_emb", np.zeros((len(folds), 3))
            for fold in np.unique(folds):
                train = (folds != fold) & (data["ok"] if gated else True)
                probs[folds == fold] = (_probs(data, train, folds == fold, key)
                                        if len(np.unique(data["y_label"][train])) == 3 else 1 / 3)
            within[path.stem][title] = summarise(*segment_score(data, probs, gated, 3, SEGMENT), 3)
    days = [p.stem.split("_")[1][:10] for p in paths]
    unique, across = sorted(set(days)), {}
    for i, data in enumerate(parts):
        data["block"] = data["block"] + 1000 * i
    everything = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    day = np.repeat(days, [len(d["block"]) for d in parts])
    for title, key in KEYS.items():
        gated, pairs = key == "X_emb", []
        for k in range(4):
            held = np.isin(day, unique[k::4])
            probs = _probs(everything, ~held & (everything["ok"] if gated else True), held, key)
            test = {k: everything[k][held] for k in ("block", "ok", "y_label")}
            pairs.append(segment_score(test, probs, gated, 3, SEGMENT))
        truth, guess = (np.concatenate(x) for x in zip(*pairs))
        across[title] = summarise(truth, guess, 3)
        sides = (truth > 0) & (guess > 0)
        across[title].update(rest_called_action=float((guess[truth == 0] > 0).mean()),
                             right_side=float((guess[sides] == truth[sides]).mean()))
    return dict(within=within, across=across)


def report(result, name):
    """Join with the saved scores of the other decoders on exactly the same recordings."""
    from scipy.stats import wilcoxon
    saved = json.loads((ROOT / "results" / "public_benchmark.json").read_text(encoding="utf-8"))
    if set(saved["within"]) != set(result["within"]):
        raise ValueError("Hai lần đo dùng các bản ghi khác nhau, không so sánh được.")
    rows = {k: {**saved["within"][k], **v} for k, v in result["within"].items()}
    across = {**saved["across"], **result["across"]}
    main = next(iter(KEYS))
    values = {t: np.array([r[t]["balanced_accuracy"] for r in rows.values()]) for t in across}
    lines = [f"# Universal Brain ({name})", "",
             "| Hệ thống | Riêng từng bản ghi | Độ lệch | Chéo ngày | UB trừ hệ thống này | p | hơn/kém |",
             "|---|---|---|---|---|---|---|"]
    for title, v in sorted(values.items(), key=lambda x: -x[1].mean()):
        gap = values[main] - v
        p = "-" if title == main else f"{wilcoxon(gap).pvalue:.3f}"
        lines.append(f"| {title} | {v.mean():.3f} | {v.std(ddof=1):.2f} | "
                     f"{across[title]['balanced_accuracy']:.3f} | {gap.mean():+.3f} | {p} | "
                     f"{(gap > 0).sum()}/{(gap < 0).sum()} |")
    lines += [""] + [f"- {t}: nghỉ mà đoán trái/phải {a['rest_called_action']:.0%}, "
                     f"đúng bên {a['right_side']:.2f}" for t, a in result["across"].items()]
    return "\n".join(lines) + "\n"


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("embed", "score"))
    p.add_argument("--size", default="tiny", choices=("xtiny", "tiny", "small", "base"))
    p.add_argument("--band", default="native", choices=tuple(BANDS))
    p.add_argument("--patches", type=int, default=MAX_PATCHES, help="ngữ cảnh tối đa, mỗi patch 0,5 giây")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--share", default="0/1", help="ví dụ 0/2 và 1/2 để chạy hai tiến trình")
    a = p.parse_args()
    if a.step == "embed":
        embed(a.size, a.band, a.patches, a.threads, tuple(int(v) for v in a.share.split("/")))
        return
    name = folder(a.size, a.band, a.patches).name
    result = score(a.size, a.band, a.patches)
    text, target = report(result, name), ROOT / "results"
    (target / f"universal_brain_{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
    (target / f"universal_brain_{name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
