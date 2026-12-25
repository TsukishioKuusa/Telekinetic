"""Offline Key 1 ablation: Universal Brain next to the existing decoders, per participant.

    recording -> gates and 1 s windows (protocol.py) -> existing decoders
              -> raw EEG again -> frozen encoder tokens (cached) -> LDA / logistic regression

Every system gets the same windows, folds and question rule (fusion.Dialogue), so the rates of
false questions compare directly. Nothing here is reachable from live.py, gates.py or arm.py:
the Universal Brain heads are deliberately not in decoders.DECODERS, which live use reads.

Task ([ubm] task):
  alpha    Key 1 of the paper: eyes closed means select, everything else means no-select
  imagery  the mental tasks of [tasks], as in the live pipeline

Context of the encoder ([ubm] context in config.toml):
  grow    starts at 1 s after each cue and grows to context_s, never into the previous cue
  strict  exactly 8 s; windows with less history are dropped for EVERY system, and the
          growing context is scored on those same windows for comparison
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import ROOT
from . import universal_brain as ub
from .decoders import DECODERS, LdaDecoder, TorchDecoder, merge
from .fusion import Dialogue
from .protocol import extract_windows, load_recording, subset
from .training import (SYSTEMS, assign_folds, calibrate_gates, out_of_fold, segment_score, summarise,
                       table)

IDLE = ("jaw", "head", "talk", "chew", "yawn")  # idle activities: scored, never trained on
STRICT = 16                                     # patches in the 8 s windows of pretraining
SWEEP = np.round(np.arange(0.35, 0.96, 0.05), 2)
CACHE = ROOT / "embeddings"
TASKS = dict(alpha="nhắm mắt = chọn, mọi thứ khác = không chọn", imagery="tưởng tượng vận động")


class _Lda(LdaDecoder):
    @classmethod
    def features(cls, data):
        return data[cls.key].reshape(len(data[cls.key]), -1)


class _LogReg:
    """Standardised features and L2 logistic regression with balanced classes."""
    c = 0.1

    def fit(self, data, y, classes):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.classes = classes
        self.model = make_pipeline(StandardScaler(), LogisticRegression(
            C=self.c, class_weight="balanced", max_iter=2000)).fit(self._x(data), y)
        return self

    def _x(self, data):
        return data[self.key].reshape(len(data[self.key]), -1).astype(float)

    def predict(self, data):
        out = np.zeros((len(data[self.key]), self.classes))
        out[:, self.model.classes_] = self.model.predict_proba(self._x(data))
        return out


def _head(base, name, key):
    return type(name, (base,), dict(name=name, key=key))


HEADS = {name: _head(base, name, key) for name, base, key in (
    ("ubm_lda", _Lda, "X_ubm"), ("ubm_logreg", _LogReg, "X_ubm"),
    ("ubm_last_lda", _Lda, "X_ubm_last"), ("ubm_last_logreg", _LogReg, "X_ubm_last"),
    ("ubm_short_lda", _Lda, "X_ubm_short"), ("ubm_short_logreg", _LogReg, "X_ubm_short"),
    ("muse_context", _Lda, "X_muse"), ("artifact_context", _Lda, "X_artifact"))}


def systems(cfg):
    """(title, decoder, uses the gates): the existing ones, then Universal Brain and its controls."""
    last = f"{cfg['last_patches'] / 2:g} s cuối"
    rows = [*SYSTEMS, ("UBM + LDA + cổng", "ubm_lda", True), ("UBM + logistic + cổng", "ubm_logreg", True),
            (f"UBM {last} + LDA + cổng", "ubm_last_lda", True),
            (f"UBM {last} + logistic + cổng", "ubm_last_logreg", True),
            ("UBM + LDA, không cổng", "ubm_lda", False)]
    if cfg["context"] == "strict":
        short = f"UBM ngữ cảnh {cfg['context_s']:g} s"
        rows += [(f"{short} + LDA + cổng", "ubm_short_lda", True),
                 (f"{short} + logistic + cổng", "ubm_short_logreg", True)]
    # The encoder sees more seconds than a 1 s window; these simple features see the same ones.
    return rows + [("Baseline Muse, cùng ngữ cảnh", "muse_context", False),
                   ("Đối chứng, cùng ngữ cảnh", "artifact_context", False)]


# ---- windows ---------------------------------------------------------------------------------

def task_config(config):
    """The config with the task list this comparison decodes. The live [tasks] stay as they are."""
    task = config["ubm"]["task"]
    if task not in TASKS:
        raise ValueError(f"[ubm] task phải là một trong: {', '.join(TASKS)}.")
    return {**config, "tasks": dict(closed="SELECT")} if task == "alpha" else config


def check_settings(config):
    cfg = config["ubm"]
    pipeline_hop = config["eeg"]["hop_samples"] / 256
    step = cfg["hop_s"] / pipeline_hop
    if step < 1 or step != int(step):
        raise ValueError(f"[ubm] hop_s phải là bội số của {pipeline_hop} s.")
    if cfg["context"] not in ("grow", "strict") or cfg["prep"] not in ("causal", "package") \
            or cfg["pooling"] not in ("mean", "electrode") or cfg["split"] not in ("block", "session"):
        raise ValueError("Giá trị trong [ubm] không hợp lệ, xem chú thích trong config.toml.")
    most = round(cfg["context_s"] * 2)
    if not 2 <= most <= STRICT or cfg["last_patches"] < 1:
        raise ValueError("[ubm] context_s phải từ 1 đến 8 và last_patches ít nhất là 1.")
    return int(step), most


def windows(recs, config):
    """All windows of one participant, idle activities included, with their usable history."""
    step, most = check_settings(config)
    cfg = config["ubm"]
    gates, notes = calibrate_gates(recs[0], config)
    parts = []
    for i, rec in enumerate(recs):
        data = extract_windows(rec, merge(config, gates), step, IDLE)
        if not len(data["y_label"]):
            continue
        cues = rec["cues"]
        data["activity"] = np.array([cues[b][0] for b in data["block"]])
        data["cue_t"] = np.array([cues[b][1] for b in data["block"]], float)
        data["history"] = ub.context_patches(data["timestamps"], data["block"], STRICT, cfg["hop_s"])
        look = STRICT if cfg["context"] == "strict" else most
        for key, raw in ub.simple_features(data["X_raw"], data["X_imu"]).items():
            data[key] = ub.look_back(raw, np.minimum(data["history"], look), cfg["hop_s"])
        data["patches"] = np.minimum(data["history"], look)
        data["rec"] = np.full(len(data["block"]), i)
        data["block"] = data["block"] + 1000 * i
        if cfg["context"] == "strict":
            data = subset(data, data["history"] == STRICT)
        parts.append(data)
    if not parts:
        raise ValueError("Không có cửa sổ nào dùng được trong các bản ghi này.")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, notes


def split(data, how="block"):
    """Fold of every window: whole cue blocks, or whole recordings. None if impossible."""
    train = ~np.isin(data["activity"], IDLE)
    if how == "session":
        folds = data["rec"].copy()
        classes = len(set(data["y_label"][train]))
        enough = [len(set(data["y_label"][train & (folds != f)])) == classes for f in set(folds)]
        return folds if len(enough) > 1 and all(enough) else None
    inner = assign_folds(subset(data, train))
    if inner is None:
        return None
    folds = np.zeros(len(train), int)
    folds[train] = inner
    # Activity blocks are never trained on, so any model may score them: share them out.
    for i, block in enumerate(np.unique(data["block"][~train])):
        folds[data["block"] == block] = i % (inner.max() + 1)
    return folds


def overlaps(data, train, test):
    """Which `train` windows share at least one raw sample with a `test` window."""
    stop = data["timestamps"]
    start = stop - data["patches"] * 0.5
    shared = np.zeros(len(stop), bool)
    for rec in np.unique(data["rec"]):
        a, b = (np.flatnonzero(m & (data["rec"] == rec)) for m in (train, test))
        if len(a) and len(b):
            shared[a] = ((start[a][:, None] < stop[b] - 1e-6) & (stop[a][:, None] > start[b] + 1e-6)).any(1)
    return shared


# ---- embeddings ------------------------------------------------------------------------------

def embed(rec, stamps, patches, cfg, file, loader=ub.load_encoder):
    """Tokens (n, 4, max patches, width), the newest patch last and NaN before a short context.

    Cached in `file`; a changed recording, window or setting is computed again.
    Returns (tokens, milliseconds of CPU time per window at the longest context).
    """
    key = hashlib.sha256(repr((cfg["size"], cfg["prep"])).encode())
    for part in (rec["eeg"], stamps, patches):
        key.update(np.ascontiguousarray(part).tobytes())
    key = key.hexdigest()
    if file.exists():
        with np.load(file, allow_pickle=False) as f:
            if str(f["key"]) == key:
                return f["tokens"].astype(np.float32), float(f["ms"])
    encoder, where = loader(cfg["size"], cfg["threads"]), ub.positions()
    x = ub.prepare_signal(rec["eeg"]) if cfg["prep"] == "causal" else ub.package_signal(rec["eeg"], cfg["size"])
    ends = np.searchsorted(rec["eeg_t"], stamps - 1e-6) + 1
    most, tokens = int(patches.max()), None
    for n in np.unique(patches):
        rows = np.flatnonzero(patches == n)
        for part in np.array_split(rows, max(1, len(rows) // 32)):
            out = ub.encode_tokens(encoder, ub.cut(x, ends[part], n), where)
            if tokens is None:
                tokens = np.full((len(stamps), 4, most, out.shape[-1]), np.nan, np.float16)
            tokens[part, :, most - n:] = out
    one = ub.cut(x, ends[patches == most][:1], most)
    times = []
    for _ in range(12):
        began = time.perf_counter()
        ub.encode_tokens(encoder, one, where)
        times.append(1000 * (time.perf_counter() - began))
    ms = float(np.median(times[2:]))
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, tokens=tokens, ms=ms, key=key)
    temporary.replace(file)
    return tokens.astype(np.float32), ms


def pool(tokens, how="mean", last=None):
    """Average over time (the newest `last` patches, or all), and over electrodes for "mean"."""
    tokens = tokens if last is None else tokens[:, :, -last:]
    return np.nanmean(tokens, axis=(1, 2) if how == "mean" else 2)


def add_embeddings(data, recs, paths, name, cfg, most, loader=ub.load_encoder):
    """Put the pooled embeddings into data. Returns encoder milliseconds per window."""
    looks = dict(X_ubm=data["patches"])
    if cfg["context"] == "strict":
        looks["X_ubm_short"] = np.minimum(data["patches"], most)
    ms = {}
    for key, patches in looks.items():
        parts = {}
        for i in np.unique(data["rec"]):
            rows = data["rec"] == i
            label = f"{cfg['size']}_{cfg['prep']}_{cfg['context']}{patches.max() / 2:g}s_hop{cfg['hop_s']:g}"
            tokens, ms[key] = embed(recs[i], data["timestamps"][rows], patches[rows], cfg,
                                    CACHE / name / f"{Path(paths[i]).stem}_{label}.npz", loader)
            parts.setdefault(key, []).append(pool(tokens, cfg["pooling"]))
            if key == "X_ubm":
                parts.setdefault("X_ubm_last", []).append(pool(tokens, cfg["pooling"], cfg["last_patches"]))
        data.update({k: np.concatenate(v) for k, v in parts.items()})
    return ms


# ---- scoring ---------------------------------------------------------------------------------

def questions(data, probs, gated, config, threshold=None):
    """When the live dialogue would have asked the wearer: [(block, activity, time, label)].

    An unanswered question closes after confirm_timeout_s, as live. Averaging covers the same
    seconds as live, although offline windows are hop_s apart. Each cue starts afresh.
    """
    cfg = dict(config["dialogue"])
    live_hop = config["eeg"]["hop_samples"] / 256
    cfg["average_windows"] = max(1, round(cfg["average_windows"] * live_hop / config["ubm"]["hop_s"]))
    if threshold is not None:
        cfg["ask_threshold"] = threshold
    asked = []
    for block in np.unique(data["block"]):
        talk = Dialogue(cfg, ["rest", *config["tasks"]], "jaw")
        for i in np.flatnonzero(data["block"] == block):
            t, status = data["timestamps"][i], data["status"][i]
            if not gated or status == "ok":
                events = talk.neural(probs[i], t)
            else:  # as Pipeline._decide: muscle activity pauses, anything else cancels
                events = talk.tick(t) if status == "jaw" else talk.cancel(t)
            asked += [(int(block), str(data["activity"][i]), e["t"], e["label"])
                      for e in events if e["kind"] == "ask"]
    return asked


def proposal_scores(data, asked, config):
    """False questions per idle minute (all, and per activity), hits and delay from the cue."""
    tasks, hop = list(config["tasks"]), config["ubm"]["hop_s"]
    idle = ~np.isin(data["activity"], tasks)
    counts = {a: sum(q[1] == a for q in asked) for a in np.unique(data["activity"][idle]).tolist()}
    minutes = {a: float((data["activity"] == a).sum() * hop / 60) for a in counts}
    hits, delays, blocks = 0, [], np.unique(data["block"][~idle])
    for block in blocks:
        mine = [q for q in asked if q[0] == block]
        if mine and mine[0][3] == mine[0][1]:  # the first question names the cued task
            hits += 1
            delays.append(mine[0][2] - data["cue_t"][data["block"] == block][0])
    total = sum(minutes.values())
    return dict(false_per_min=sum(counts.values()) / total if total else None,
                by_activity={a: counts[a] / minutes[a] for a in counts}, idle_minutes=minutes,
                hit_rate=hits / len(blocks) if len(blocks) else None,
                median_delay_s=float(np.median(delays)) if delays else None)


def score_system(data, probs, gated, config):
    classes, segment = 1 + len(config["tasks"]), max(1, round(4 / config["ubm"]["hop_s"]))
    cued = subset({k: data[k] for k in ("block", "ok", "y_label", "activity")}, ~np.isin(data["activity"], IDLE))
    row = summarise(*segment_score(cued, probs[~np.isin(data["activity"], IDLE)], gated, classes, segment), classes)
    row.update(proposal_scores(data, questions(data, probs, gated, config), config))
    # One threshold is not equally strict for every decoder, so compare at equal hit rate too.
    curve = []
    for threshold in SWEEP:
        s = proposal_scores(data, questions(data, probs, gated, config, float(threshold)), config)
        curve.append(dict(threshold=float(threshold), false_per_min=s["false_per_min"], hit_rate=s["hit_rate"]))
    enough = [c["false_per_min"] for c in curve
              if c["false_per_min"] is not None and (c["hit_rate"] or 0) >= config["ubm"]["match_hit_rate"]]
    return dict(row, matched_false_per_min=min(enough) if enough else None, curve=curve)


def run_participant(name, paths, config, loader=ub.load_encoder):
    """Scores of every system on one participant's recordings, or None with too few blocks."""
    config = task_config(config)
    cfg, (_, most) = config["ubm"], check_settings(config)
    TorchDecoder.threads = cfg["threads"]  # participants may run in parallel
    recs = [load_recording(p) for p in paths]
    data, notes = windows(recs, config)
    folds = split(data, cfg["split"])
    classes = 1 + len(config["tasks"])
    trained = ~np.isin(data["activity"], IDLE)
    if folds is None or len(set(data["y_label"][trained])) < classes:
        return None
    ms = add_embeddings(data, recs, paths, name, cfg, most, loader)
    _LogReg.c = cfg["logreg_c"]
    removed = []

    def usable(fold):
        shared = overlaps(data, trained & (folds != fold), folds == fold)
        removed.append(int(shared.sum()))
        return trained & ~shared

    keep = {fold: usable(fold) for fold in np.unique(folds)}
    chosen = systems(cfg)
    probs = out_of_fold(data, classes, folds, chosen, {**DECODERS, **HEADS}, keep)
    return dict(systems={t: score_system(data, probs[t], gated, config) for t, _, gated in chosen},
                encoder_ms=ms, windows=len(folds), folds=len(keep), purged=sum(removed), warnings=notes,
                synthetic=any(bool(r["meta"].get("synthetic")) for r in recs))


# ---- report ----------------------------------------------------------------------------------

COLUMNS = dict(balanced_accuracy="Balanced acc.", false_per_min="Hỏi sai/phút nghỉ", hit_rate="Hỏi đúng",
               median_delay_s="Độ trễ (s)", matched_false_per_min="Hỏi sai/phút khi hỏi đúng đủ mức")


def average(results):
    """Mean over participants. A missing value is left out, except in the matched column."""
    def mean(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None
    rows = {}
    for title in next(iter(results.values()))["systems"]:
        each = [r["systems"][title] for r in results.values()]
        rows[title] = {k: mean([e[k] for e in each]) for k in COLUMNS}
        if any(e["matched_false_per_min"] is None for e in each):
            rows[title]["matched_false_per_min"] = None  # skipping the hard participants would flatter it
        rows[title]["by_activity"] = {a: mean([e["by_activity"].get(a) for e in each])
                                      for a in sorted({a for e in each for a in e["by_activity"]})}
    return rows


def _tables(rows):
    activities = sorted({a for r in rows.values() for a in r["by_activity"]})
    split_up = {t: {a: r["by_activity"].get(a) for a in activities} for t, r in rows.items()}
    return [table(rows, COLUMNS), "", "Hỏi sai mỗi phút, theo hoạt động lúc nghỉ:", "",
            table(split_up, {a: a for a in activities}), ""]


def report(results, config):
    cfg = config["ubm"]
    synthetic = any(r["synthetic"] for r in results.values())
    text = ["# So sánh Universal Brain với các mô hình hiện có (chỉ ngoại tuyến)", ""]
    if synthetic:
        text += ["**CÓ DỮ LIỆU MÔ PHỎNG. Chỉ chứng minh phần mềm chạy đúng, không phải kết quả nghiên cứu.**", ""]
    text += [f"Nhiệm vụ: {TASKS[cfg['task']]}.", "", f"Cài đặt: {', '.join(f'{k}={v}' for k, v in cfg.items())}. Đoán mò = {1 / (1 + len(config['tasks'])):.2f}.",
             "", "Hỏi sai = máy hỏi trong lúc nghỉ hoặc đang làm một hoạt động không phải ra lệnh. Mọi hệ thống dùng cùng "
             "cửa sổ, cùng cách chia và cùng luật hỏi. Cột cuối là số lần hỏi sai thấp nhất ở ngưỡng mà ít nhất "
             f"{cfg['match_hit_rate']:.0%} lượt được hỏi đúng; ngưỡng đó chọn trên chính dữ liệu kiểm tra nên chỉ để so sánh.", ""]
    if cfg["task"] == "alpha":
        text += ["Nhắm mắt cũng làm mất chớp mắt và đổi tín hiệu cơ quanh mắt. Nếu dòng đối chứng ngang các mô hình "
                 "khác thì chưa thể kết luận mô hình đọc sóng alpha.", ""]
    if len(results) > 1:
        text += [f"## Trung bình {len(results)} người/bản ghi", "", *_tables(average(results))]
    for name, r in results.items():
        ms = ", ".join(f"{k} {v:.0f} ms" for k, v in r["encoder_ms"].items())
        text += [f"## {name}", "", f"{r['windows']} cửa sổ, {r['folds']} phần, bỏ {r['purged']} cửa sổ học bị chồng lấn. "
                 f"Encoder trên CPU mỗi cửa sổ: {ms}.", "", *_tables(r["systems"])]
        text += [f"- CẢNH BÁO: {w}" for w in r["warnings"]]
    return "\n".join(text) + "\n"


def run(participants, config, name, workers=1):
    """participants: {name: [recordings, calibration first]}. Writes results/ubm_<name>.md and .json."""
    from concurrent.futures import ProcessPoolExecutor
    config = task_config(config)
    check_settings(config)
    results = {}
    with ProcessPoolExecutor(max(1, min(workers, len(participants)))) as pool_:
        jobs = {who: pool_.submit(run_participant, who, paths, config) for who, paths in participants.items()}
        for who, job in jobs.items():
            result = job.result()
            print(who, "xong" if result else "bỏ qua: không đủ khối để kiểm định chéo", flush=True)
            if result:
                results[who] = result
    if not results:
        raise ValueError("Không bản ghi nào đủ khối nghỉ và khối nhiệm vụ để kiểm định chéo.")
    text, folder = report(results, config), ROOT / "results"
    folder.mkdir(exist_ok=True)
    (folder / f"ubm_{name}.md").write_text(text, encoding="utf-8")
    (folder / f"ubm_{name}.json").write_text(json.dumps(dict(settings=config["ubm"], participants=results), indent=1,
                                                        ensure_ascii=False), encoding="utf-8")
    return text + f"\nĐã lưu {folder / f'ubm_{name}.md'}"
