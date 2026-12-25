"""Per-user calibration, and the comparison of the pipeline with the baselines."""
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .decoders import DECODERS, labels_of, load_model, merge, save_model
from .fusion import MODES
from .gates import JawGate, MotionGate
from .pipeline import Pipeline, run_recording
from .protocol import extract_windows, subset

SEGMENT = 16   # windows averaged for one offline guess (about 4 s at one window per 0.25 s)
# How each decoder is scored: (name in reports, decoder, uses the artifact gates)
SYSTEMS = (("EEGNet + cổng (pipeline)", "eegnet", True), ("ShallowConvNet + cổng", "shallow", True),
           ("PSD 8-12 Hz + LDA + cổng", "psd_lda", True), ("EEGNet, không cổng", "eegnet", False),
           ("Baseline Muse (5 dải tần thô + LDA)", "muse", False),
           ("Đối chứng: chỉ mắt, cơ, chuyển động", "artifact", False))


def _in_blocks(t, cues, labels):
    t = np.asarray(t)
    mask = np.zeros(len(t), bool)
    for label, start, stop, _ in cues:
        if label in labels:
            mask |= (t >= start + 1) & (t <= stop)
    return mask


def calibrate_gates(rec, config):
    """Put each threshold between quiet blocks and jaw/head blocks. Returns (gates, warnings).

    Task labels are never used, so this cannot leak class information into a comparison.
    """
    thinking = labels_of(config)
    jaw, motion = JawGate(config["jaw"], config["eeg"]["line_hz"]), MotionGate(config["motion"])
    jaw.push(rec["eeg"], rec["eeg_t"])
    quiet_imu = rec["imu"][_in_blocks(rec["imu_t"], rec["cues"], thinking)]
    bias = np.nanmedian(quiet_imu[:, 3:], axis=0) if len(quiet_imu) else np.zeros(3)
    motion.bias = bias
    motion.push(rec["imu"], rec["imu_t"])
    gates, warnings = dict(jaw={}, motion=dict(gyro_bias=bias.tolist())), []

    trace = np.asarray(jaw.trace).reshape(-1, 2)
    quiet = trace[_in_blocks(trace[:, 0], rec["cues"], thinking), 1]
    active = trace[_in_blocks(trace[:, 0], rec["cues"], ("jaw",)), 1]
    if len(quiet) and len(active):
        low, high = np.percentile(quiet, 99), np.percentile(active, 70)
        if high > 1.5 * low:
            gates["jaw"]["rms_min_uv"] = float(np.sqrt(low * high))
        else:
            warnings.append(f"Cắn hàm không rõ (nghỉ {low:.0f} µV, cắn {high:.0f} µV). "
                            "Chỉnh TP9/TP10 sát da rồi hiệu chuẩn lại.")

    trace = np.asarray(motion.trace).reshape(-1, 4)
    # Jaw blocks count as quiet: clenching must not look like head movement.
    quiet = trace[_in_blocks(trace[:, 0], rec["cues"], (*thinking, "jaw")), 1:]
    active = trace[_in_blocks(trace[:, 0], rec["cues"], ("head",)), 1:]
    if len(quiet) and len(active):
        low, high = np.percentile(quiet, 99, axis=0), np.percentile(active, 50, axis=0)
        for i, key in enumerate(("acc_threshold_g", "gyro_threshold_dps", "jerk_threshold_gps")):
            default = config["motion"][key]
            gates["motion"][key] = float(np.clip(np.sqrt(low[i] * high[i]), default / 2, default * 3))
        if (high < 1.5 * low).all():
            warnings.append("Cử động đầu không khác lúc ngồi yên. Kiểm tra luồng ACC/GYRO.")
    elif not len(quiet):
        warnings.append("Không có dữ liệu IMU: cổng chuyển động sẽ chặn mọi lệnh.")
    return gates, warnings


def assign_folds(data, most=5):
    """Whole cue blocks go to one fold, and every fold holds every class. None if impossible."""
    blocks = {}
    for block, label in zip(data["block"], data["y_label"]):
        blocks.setdefault(int(label), [])
        if block not in blocks[int(label)]:
            blocks[int(label)].append(block)
    folds = min([most, *(len(b) for b in blocks.values())])
    if len(blocks) < 2 or folds < 2:
        return None
    where = {b: i % folds for group in blocks.values() for i, b in enumerate(group)}
    return np.array([where[b] for b in data["block"]])


def segment_score(data, probs, gated, classes, segment=SEGMENT):
    """Average the windows of each ~4 s segment, as the live dialogue does, and score the guesses.

    A segment whose windows were mostly rejected gets no guess and counts as wrong, so a
    system cannot look better by discarding difficult data.
    """
    truth, guess = [], []
    for block in np.unique(data["block"]):
        index = np.flatnonzero(data["block"] == block)
        for part in np.array_split(index, max(1, round(len(index) / segment))):
            use = part[data["ok"][part]] if gated else part
            truth.append(data["y_label"][part[0]])
            guess.append(int(probs[use].mean(axis=0).argmax()) if len(use) >= len(part) / 4 else -1)
    return np.array(truth), np.array(guess)


def summarise(truth, guess, classes):
    def balanced(t, g):
        return float(np.mean([(g[t == c] == c).mean() for c in range(classes) if (t == c).any()]))
    made = guess >= 0
    return dict(balanced_accuracy=balanced(truth, guess), coverage=float(made.mean()),
                accuracy_when_guessing=balanced(truth[made], guess[made]) if made.any() else None,
                segments=int(len(truth)))


def out_of_fold(data, classes, folds, systems=SYSTEMS, decoders=DECODERS, usable=None):
    """Probabilities of every window from models that never saw its fold: {system: (n, classes)}.

    usable = {fold: mask} limits further which windows may train the model that scores the fold.
    """
    results = {}
    for title, name, gated in systems:
        probs = np.zeros((len(folds), classes))
        for fold in np.unique(folds):
            train = (folds != fold) & (data["ok"] if gated else True)
            if usable is not None:
                train = train & usable[fold]
            if len(np.unique(data["y_label"][train])) < classes:
                probs[folds == fold] = 1 / classes
                continue
            model = decoders[name]().fit(subset(data, train), data["y_label"][train], classes)
            probs[folds == fold] = model.predict(subset(data, folds == fold))
        results[title] = probs
    return results


def cross_validate(data, classes, folds, segment=SEGMENT, systems=SYSTEMS):
    """Out-of-fold segment guesses of every system. Returns {system: summary}."""
    probs = out_of_fold(data, classes, folds, systems)
    return {title: summarise(*segment_score(data, probs[title], gated, classes, segment), classes)
            for title, _, gated in systems}


def train_user(rec, config, folder):
    gates, warnings = calibrate_gates(rec, config)
    labels = labels_of(config)
    data = extract_windows(rec, merge(config, gates))
    clean = subset(data, data["ok"])
    count = np.bincount(clean["y_label"], minlength=len(labels))
    if count.min() < 40:
        detail = ", ".join(f"{k} {n}" for k, n in zip(labels, count))
        raise ValueError(f"Quá ít cửa sổ sạch ({detail}). Kiểm tra tiếp xúc điện cực, ngồi yên "
                         "rồi hiệu chuẩn lại. " + " ".join(warnings))
    decoders, seconds = [], {}
    for name, cls in DECODERS.items():
        began = time.perf_counter()
        use = data if name in ("muse", "artifact") else clean
        decoders.append(cls().fit(use, use["y_label"], len(labels)))
        seconds[name] = round(time.perf_counter() - began, 2)
    info = dict(created=datetime.now().isoformat(timespec="seconds"),
                windows=dict(zip(labels, count.tolist())), train_seconds=seconds,
                synthetic=bool(rec["meta"].get("synthetic")))
    save_model(folder, decoders, gates, labels, info)
    np.savez_compressed(Path(folder) / "windows.npz", **data)
    return info, warnings


def score_session(rec, commands, labels):
    """Trial result: the first command must be the cued action; rest and head need none."""
    rows = dict(action=[], rest=[], head=[])
    wrong, delays, seconds = 0, [], 0.0
    for label, start, stop, _ in rec["cues"]:
        inside = [c for c in commands if start <= c["t"] < stop]
        seconds += stop - start
        if label in labels[1:]:
            rows["action"].append(bool(inside) and inside[0]["label"] == label)
            wrong += sum(c["label"] != label for c in inside)
            if rows["action"][-1]:
                delays.append(inside[0]["t"] - start)
        else:
            rows[label].append(not inside)
            wrong += len(inside)
    rate = {k: float(np.mean(v)) if v else None for k, v in rows.items()}
    return dict(correct_action=rate["action"], rest_quiet=rate["rest"], head_quiet=rate["head"],
                wrong_per_min=wrong / seconds * 60, median_delay_s=float(np.median(delays)) if delays else None)


def compare_session(rec, config, folder):
    """What the arm would have done in this session, with and without the safety keys.

    Only the first row contains the wearer's real answers; they were given to EEGNet's
    questions, so other decoders can only be compared without a confirmation.
    """
    mode = MODES[rec["meta"].get("condition") or "C"]
    systems = {
        f"Pipeline đầy đủ (điều kiện {rec['meta'].get('condition')})": ("eegnet", mode, True),
        "EEGNet + IMU, không hỏi xác nhận": ("eegnet", "none", True),
        "EEGNet, không IMU, không xác nhận": ("eegnet", "none", False),
        "Baseline Muse, không IMU, không xác nhận": ("muse", "none", False),
    }
    result = {}
    for title, (name, how, gated) in systems.items():
        decoder, cfg = load_model(folder, name, config)
        if not result and rec["meta"].get("live_events") is not None:
            commands = [e for e in rec["meta"]["live_events"] if e["kind"] == "command"]
        else:
            commands = run_recording(Pipeline(cfg, decoder, how, gated), rec, trials=True).commands
        result[title] = score_session(rec, commands, labels_of(config))
    return result


def table(rows, columns):
    def show(v):
        return "-" if v is None else f"{v:.2f}"
    lines = ["| Hệ thống | " + " | ".join(columns.values()) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(show(r[k]) for k in columns) + " |" for name, r in rows.items()]
    return "\n".join(lines)


CV_COLUMNS = dict(balanced_accuracy="Balanced acc.", coverage="Tỉ lệ có đoán",
                  accuracy_when_guessing="Acc. khi có đoán")


def write_report(folder, labels, cv, sessions, synthetic):
    text = ["# So sánh pipeline và baseline", ""]
    if synthetic:
        text += ["**DỮ LIỆU MÔ PHỎNG. Chỉ chứng minh phần mềm chạy đúng, không phải kết quả nghiên cứu.**", ""]
    text += [f"## Đoán ý nghĩ: {', '.join(labels)} (đoán mò = {1 / len(labels):.2f})", "",
             table(cv, CV_COLUMNS), "",
             "Kiểm định chéo theo khối trên bản hiệu chuẩn, mỗi lần đoán dùng khoảng 4 giây EEG. Đoạn bị cổng "
             "loại được tính là sai. Nếu dòng đối chứng ngang EEGNet thì mô hình có thể đang đọc cơ và mắt, "
             "chưa chắc là ý nghĩ.", ""]
    for name, rows in sessions.items():
        text += [f"## Phiên {name}", "",
                 table(rows, dict(correct_action="Đúng hành động", rest_quiet="Nghỉ: không ra lệnh",
                                  head_quiet="Lắc đầu: không ra lệnh", wrong_per_min="Lệnh sai/phút",
                                  median_delay_s="Độ trễ (s)")), ""]
    folder = Path(folder)
    (folder / "report.md").write_text("\n".join(text), encoding="utf-8")
    (folder / "report.json").write_text(json.dumps(dict(cv=cv, sessions=sessions, synthetic=synthetic),
                                                   indent=2, ensure_ascii=False), encoding="utf-8")
    return "\n".join(text)
