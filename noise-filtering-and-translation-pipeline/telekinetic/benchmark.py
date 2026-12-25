"""Compare the decoders on the public Muse 2 motor-imagery recordings (real people).

  within  train and test inside one recording, whole cue blocks held out
  across  train on other recording days, test on unseen ones (no calibration)

Every finished part is saved at once in results/public_benchmark_parts, so running the same
command again after an interruption only computes what is missing. Log: logs/benchmark.log
"""
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from pathlib import Path

import numpy as np

from . import ROOT, load_config
from .decoders import TorchDecoder, merge
from .protocol import extract_windows, load_recording
from .public_data import FOLDER, prepare
from .training import CV_COLUMNS, SYSTEMS, assign_folds, calibrate_gates, cross_validate, table

LABELS = ("rest", "left", "right")
STEP, SEGMENT = 2, 8  # one window per 0.5 s, 8 windows = 4 s per guess
WITHIN_STEPS, ACROSS_STEPS = 2000, 4000  # most training steps of a network


def _config():
    config = load_config()
    config["tasks"] = dict(left="TURN_LEFT", right="TURN_RIGHT")
    return config


def _windows(path):
    cache = FOLDER / "windows" / Path(path).name
    if not cache.exists():
        config, rec = _config(), load_recording(path)
        gates, _ = calibrate_gates(rec, config)
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, **extract_windows(rec, merge(config, gates), STEP))
    with np.load(cache) as f:
        return {k: f[k] for k in f.files}


def _within(args):
    """Score of one system on one recording, or None if the recording has too few blocks."""
    path, system = args
    TorchDecoder.threads, TorchDecoder.max_steps = 1, WITHIN_STEPS  # recordings run in parallel
    data = _windows(path)
    folds = assign_folds(data) if len(set(data["y_label"])) == 3 else None
    if folds is None:
        return None
    return cross_validate(data, 3, folds, SEGMENT, [system])[system[0]]


def _across(args):
    """[truth, guess] of one system on one group of held-out days."""
    paths, held, system = args
    TorchDecoder.threads, TorchDecoder.max_steps = 1, ACROSS_STEPS
    parts, fold = [], []
    for i, path in enumerate(paths):
        data = _windows(path)
        data["block"] = data["block"] + 1000 * i
        parts.append(data)
        fold += [int(i in held)] * len(data["y_label"])
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts  # about 0.7 GB per worker
    fold = np.array(fold)
    from .decoders import DECODERS
    from .protocol import subset
    from .training import segment_score
    _, name, gated = system
    train = (fold == 0) & (data["ok"] if gated else True)
    model = DECODERS[name]().fit(subset(data, train), data["y_label"][train], 3)
    test = subset(data, fold == 1)
    return [x.tolist() for x in segment_score(test, model.predict(test), gated, 3, SEGMENT)]


def _log(text):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}"
    print(line, flush=True)
    path = ROOT / "logs" / "benchmark.log"
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _parts_folder(paths):
    """Parts made by other code, settings or recordings get another folder and are never mixed in."""
    here = Path(__file__).parent
    key = hashlib.sha256(repr((STEP, SEGMENT, WITHIN_STEPS, ACROSS_STEPS, [Path(p).name for p in paths])).encode())
    for name in ("decoders.py", "dsp.py", "training.py"):
        key.update((here / name).read_bytes())
    return ROOT / "results" / "public_benchmark_parts" / key.hexdigest()[:10]


def _load_part(file):
    """The saved part as {"result": ...}, or None if it is missing or was cut off while writing."""
    try:
        part = json.loads(Path(file).read_text(encoding="utf-8"))
        return part if "result" in part else None
    except (OSError, ValueError, TypeError):
        return None


def _save_part(job):
    """Runs in a worker: compute one part and put it on disk before reporting back."""
    function, args, file = job
    began = time.perf_counter()
    result, file = function(args), Path(file)
    seconds = time.perf_counter() - began
    temporary = file.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(dict(result=result, seconds=round(seconds, 1)), f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, file)
    return seconds


def run_parts(jobs, workers):
    """Compute the missing parts. jobs = [(function, args, file)]. Returns the results in order."""
    todo = [job for job in jobs if _load_part(job[2]) is None]
    _log(f"{len(jobs)} phần: {len(jobs) - len(todo)} đã có sẵn, còn {len(todo)} phải tính, {workers} tiến trình")
    failed = 0
    pool = ProcessPoolExecutor(workers)
    try:
        futures = {pool.submit(_save_part, job): Path(job[2]).stem for job in todo}
        for i, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                _log(f"[{i}/{len(todo)}] xong {name} ({future.result():.0f} s)")
            except BrokenProcessPool:
                raise
            except Exception as error:  # keep going: the other parts are still useful
                failed += 1
                _log(f"[{i}/{len(todo)}] LỖI {name}: {error!r}\n"
                     + "".join(traceback.format_exception(error)))
    except BrokenProcessPool as error:
        _log(f"DỪNG: một tiến trình con chết đột ngột (thường do hết RAM): {error}")
        raise RuntimeError("Benchmark dừng giữa chừng. Phần đã xong vẫn còn; chạy lại cùng lệnh, "
                           "nên giảm --workers.") from error
    except KeyboardInterrupt:
        _log("DỪNG: người dùng nhấn Ctrl+C. Chạy lại cùng lệnh để tiếp tục.")
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    if failed:
        raise RuntimeError(f"{failed} phần bị lỗi, xem logs/benchmark.log. Chạy lại cùng lệnh để tính lại các phần đó.")
    return [_load_part(job[2])["result"] for job in jobs]


def mean_rows(results):
    """Average over recordings, with the spread between recordings."""
    rows = {}
    for title in results[0]:
        values = [r[title] for r in results]
        rows[title] = {k: float(np.mean([v[k] for v in values if v[k] is not None]))
                       for k in ("balanced_accuracy", "coverage", "accuracy_when_guessing")}
        rows[title]["sd"] = float(np.std([v["balanced_accuracy"] for v in values], ddof=1))
    return rows


def paired_test(results, first, second):
    """Wilcoxon signed-rank p-value over recordings."""
    from scipy.stats import wilcoxon
    gap = [r[first]["balanced_accuracy"] - r[second]["balanced_accuracy"] for r in results]
    return float(np.mean(gap)), float(wilcoxon(gap).pvalue) if np.any(gap) else 1.0


def run(workers=4, networks=True, across=True):
    _log(f"Bắt đầu benchmark (PID {os.getpid()})")
    paths = prepare(workers)
    systems = [s for s in SYSTEMS if networks or s[1] not in ("eegnet", "shallow")]
    parts = _parts_folder(paths)
    parts.mkdir(parents=True, exist_ok=True)
    _log(f"Kết quả từng phần: {parts}")

    def file(kind, system, which):
        return parts / f"{kind}_{system[1]}_{'gated' if system[2] else 'raw'}_{which}.json"

    jobs = [(_within, (p, s), file("within", s, p.stem)) for p in paths for s in systems]
    split = len(jobs)
    if across:
        # The files do not name the person, so a whole day is always held out together.
        days = sorted({p.stem.split("_")[1][:10] for p in paths})
        jobs += [(_across, (paths, {i for i, p in enumerate(paths) if p.stem.split("_")[1][:10] in days[k::4]}, s),
                  file("across", s, f"fold{k}")) for s in systems for k in range(4)]
    results = run_parts(jobs, workers)

    within = {}
    for (_, (path, system), _), score in zip(jobs[:split], results):
        if score:
            within.setdefault(path.stem, {})[system[0]] = score
    rows = list(within.values())
    text = ["# Thử trên dữ liệu Muse 2 thật: nghỉ, tưởng tượng tay trái, tay phải", "",
            f"Nguồn: bộ Kaggle của M. A. Elkaffas (19 người, 30 bản ghi). Đoán mò = {1 / 3:.2f}.", "",
            f"## Hiệu chuẩn riêng từng bản ghi ({len(rows)} bản ghi có đủ khối)", "",
            table(mean_rows(rows), {**CV_COLUMNS, "sd": "Độ lệch giữa bản ghi"}), ""]
    tests = {}
    main = systems[0][0]
    for title, *_ in systems[1:]:
        gap, p = tests[title] = paired_test(rows, main, title)
        text.append(f"- {main} trừ {title}: {gap:+.3f} (Wilcoxon p = {p:.3f})")
    result = dict(within=within, tests=tests)
    if across:
        guesses = {}
        for (_, (_, _, system), _), pair in zip(jobs[split:], results[split:]):
            guesses.setdefault(system[0], []).append(pair)
        from .training import summarise
        result["across"] = {t: summarise(*(np.concatenate(x) for x in zip(*g)), 3)
                            for t, g in guesses.items()}
        text += ["", "## Không hiệu chuẩn: học từ những ngày đo khác", "",
                 table(result["across"], CV_COLUMNS)]
    folder = ROOT / "results"
    (folder / "public_benchmark.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (folder / "public_benchmark.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    _log(f"Hoàn tất. Đã lưu {folder / 'public_benchmark.md'}")
    return "\n".join(text)
