"""Recording file format, cue protocols and window extraction."""
import json
import random
from pathlib import Path

import numpy as np

from . import IMU_FS, WINDOW
from .dsp import fill_short_gaps
from .pipeline import Pipeline, run_recording

TEXT = {
    "rest": "NGHỈ: mở mắt, nhìn yên một điểm, không nghĩ gì đặc biệt",
    "left": "◄◄ TƯỞNG TƯỢNG nắm chặt TAY TRÁI liên tục (tay để yên)",
    "right": "►► TƯỞNG TƯỢNG nắm chặt TAY PHẢI liên tục (tay để yên)",
    "math": "TÍNH NHẨM: lấy 300 trừ dần cho 7",
    "music": "HÁT THẦM trong đầu một bài quen thuộc (môi để yên)",
    "memory": "NHỚ LẠI thật chi tiết một kỷ niệm vui",
    "closed": "NHẮM MẮT, thả lỏng, để yên tới khi nghe tiếng bíp tiếp theo",
    "open": "MỞ MẮT, ngồi yên chờ hướng dẫn tiếp theo",
    "jaw": "CẮN CHẶT HÀM 1 giây rồi thả 1 giây, lặp lại",
    "head": "CỬ ĐỘNG ĐẦU: quay, gật liên tục",
    "talk": "NÓI CHUYỆN: mở mắt, kể to một câu chuyện bất kỳ, không tưởng tượng nắm tay",
    "chew": "NHAI: nhai kẹo cao su hoặc nhai không đều đặn",
    "yawn": "NGÁP: ngáp thật hoặc giả vờ ngáp, lặp lại chậm",
    # Only volunteer_cues below uses the rest of these.
    "clench": "CẮN CHẶT HÀM 1 LẦN ngay khi nghe bíp rồi thả ra, mắt vẫn mở",
    "cmd_close": "RA LỆNH: NHẮM MẮT ngay. Nghe bíp tiếp theo thì CẮN HÀM 1 LẦN rồi mở mắt",
    "cmd_clench": "CẮN HÀM 1 LẦN, rồi MỞ MẮT",
    "closed_only": "NHẮM MẮT, KHÔNG cắn hàm, để yên tới khi nghe tiếng bíp tiếp theo",
    "pause": "MỞ MẮT, thả lỏng, chờ lượt tiếp theo",
    "blink": "CHỚP MẮT 1 LẦN ngay khi nghe bíp",
    "turn": "QUAY ĐẦU sang trái rồi sang phải 1 LẦN ngay khi nghe bíp, mắt mở",
    "turn_closed": "NHẮM MẮT và QUAY ĐẦU trái-phải chậm, liên tục, tới khi nghe tiếng bíp tiếp theo",
    "free": "TỰ DO: đọc hoặc xem màn hình, đổi tư thế tự nhiên, KHÔNG ra lệnh",
    "break": "HẾT MỘT PHẦN: mở mắt, thả lỏng, chờ phần tiếp theo",
}
CONFIRM = {
    "A": "",
    "B": " Khi máy hỏi ĐÚNG hành động này, tiếp tục nghĩ như vậy.",
    "C": " Khi máy hỏi ĐÚNG hành động này, cắn chặt hàm 1 giây.",
}


def calibration_cues(tasks, repetitions=6, seconds=8, seed=0):
    """About 5.5 min for two tasks. Each repetition holds every class twice in random order."""
    rng, cues = random.Random(seed), []
    for rep in range(repetitions):
        block = ["rest", *tasks] * 2
        rng.shuffle(block)
        cues += [(label, seconds, rep) for label in block]
        cues += [("jaw", 5, rep), ("head", 5, rep)] if rep % 2 == 0 else []
    return cues


def ablation_cues(tasks, repetitions=5, seconds=15, seed=0):
    """Offline ablation, about 9 min for two tasks: every class and every idle activity once per
    repetition, in random order. Cues are long enough for the encoder's full 8 s windows."""
    rng, cues = random.Random(seed), []
    for rep in range(repetitions):
        block = [(label, seconds, rep) for label in ("rest", *tasks, "head", "talk", "chew", "yawn")]
        block.append(("jaw", 5, rep))
        rng.shuffle(block)
        cues += block
    return cues


def alpha_cues(repetitions=5, seconds=15, seed=0):
    """Offline eyes-closed ablation, about 11 min. Eyes closed and rest come twice per repetition,
    every idle activity once. The wearer cannot read a cue with closed eyes, so a short `open`
    cue follows each time; it is never scored, and keeps leftover alpha out of the idle cues."""
    rng, cues = random.Random(seed), []
    for rep in range(repetitions):
        block = [(label, seconds, rep) for label in ("closed", "closed", "rest", "rest",
                                                     "head", "talk", "chew", "yawn")]
        block.append(("jaw", 5, rep))
        rng.shuffle(block)
        for cue in block:
            cues += [cue, ("open", 3, rep)] if cue[0] == "closed" else [cue]
    return cues


def volunteer_cues(seed=0, trials=None, full=False):
    """Volunteer session of VOLUNTEER_RECORDING_GUIDE.md section 4: about 12 min, or 27 min if full.

    The repetition field holds the guide's block number, 1 to 13; the short session has no block
    5 or 13 and fewer trials in the others. Blocks 6 to 12 come in an order drawn from the seed,
    as the guide asks; the others stay in place. Every cue starts with a beep, so one clench,
    blink or head turn is one cue. A command trial is three cues: `cmd_close` (eyes closed for
    4 to 6 s), `cmd_clench` (the clench that confirms) and `pause`. A cue that ends with closed
    eyes is followed by one the wearer hears as "open": they cannot read."""
    rng, blocks = random.Random(seed), {}
    trials = trials or (30 if full else 15)

    def block(number, *parts):
        blocks[number] = [(label, seconds, number) for label, seconds in parts]
        blocks[number].append(("break", 8 if full else 5, number))

    def spread(lo, hi):
        return rng.randrange(int(lo * 2), int(hi * 2) + 1) / 2  # steps of 0.5 s

    def command():
        return ("cmd_close", spread(4, 6)), ("cmd_clench", 2), ("pause", spread(4, 6) if full else spread(3, 4))

    block(3, *[cue for _ in range(trials) for cue in command()])
    if full:
        block(1, *[("rest", 60), ("closed", 60), ("open", 3)] * 2)
        block(2, *[("clench", 5)] * 10)
        block(4, *[("closed_only", 6), ("open", 6)] * 10)
        block(5, *[("clench", 12)] * 10)
        block(6, ("talk", 60))
        block(7, ("chew", 60))
        block(8, ("yawn", 60))
        block(9, *[("blink", 3)] * 20)
        block(10, *[("turn", 3)] * 20)
        block(11, *[("turn_closed", 7), ("open", 3)] * 6)
        block(12, ("free", 180))
        block(13, ("rest", 30), ("closed", 30), ("open", 3))
    else:
        block(1, *[("rest", 30), ("closed", 30), ("open", 3)] * 2)
        block(2, *[("clench", 5)] * 10)
        block(4, *[("closed_only", 6), ("open", 4)] * 6)
        block(6, ("talk", 30))
        block(7, ("chew", 30))
        block(8, ("yawn", 30))
        block(9, *[("blink", 3)] * 10)
        block(10, *[("turn", 3)] * 10)
        block(11, *[("turn_closed", 7), ("open", 3)] * 3)
        block(12, ("free", 60))
    order = [n for n in (1, 2, 3, 4, 5, *rng.sample(range(6, 13), 7), 13) if n in blocks]
    return [cue for number in order for cue in blocks[number]][:-1]


def session_cues(tasks, seed=None):
    """Study session, 6 min for two tasks: 12 action, 6 rest and 6 head-movement trials of 15 s."""
    cues = list(tasks) * (12 // len(tasks)) + ["rest", "head"] * 6
    random.Random(seed).shuffle(cues)
    return [(label, 15, i) for i, label in enumerate(cues)]


def save_recording(path, eeg, eeg_t, imu, imu_t, cues, **meta):
    """cues: list of (label, start, stop, repetition) in the same clock as the timestamps."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, eeg=np.asarray(eeg, float).reshape(-1, 4), eeg_t=np.asarray(eeg_t),
                        imu=np.asarray(imu, float).reshape(-1, 6), imu_t=np.asarray(imu_t),
                        cues=json.dumps(cues), meta=json.dumps(meta))
    return path


def load_recording(path):
    with np.load(path, allow_pickle=False) as f:
        rec = {k: f[k] for k in ("eeg", "eeg_t", "imu", "imu_t")}
        rec["cues"] = [tuple(c) for c in json.loads(str(f["cues"]))]
        rec["meta"] = json.loads(str(f["meta"]))
    return rec


class _Collector(Pipeline):
    """Keep every window and its gate status instead of decoding it."""

    def __init__(self, config):
        super().__init__(config)
        self.kept = []

    def _decide(self, t, out):
        status, _ = self.check(t)
        clean = fill_short_gaps(self.clean)
        if clean is not None and np.isfinite(self.imu).all():
            self.kept.append((t, status, clean.T, self.raw_window().T, self.imu.T))


def extract_windows(rec, config, step=1, idle=()):
    """Every window of the rest and task blocks, as a dict of arrays.

    `ok` marks the windows the gates accept; the plain baseline uses them all. The first
    second after a cue is dropped (reaction time). `block` identifies the cue and `group`
    the repetition, so overlapping windows are never split between training and test.
    step keeps every step-th window only. Cues named in `idle` are kept too, labelled as rest.
    `status` is ok or the reason the gates gave.
    """
    pipe = _Collector(config)
    run_recording(pipe, rec, chunk=config["eeg"]["hop_samples"])  # decisions fall on chunk ends
    data = {k: [] for k in ("X_eeg", "X_raw", "X_imu", "ok", "y_label", "timestamps", "group", "block", "status")}
    cues = [(i, *c) for i, c in enumerate(rec["cues"]) if c[0] in pipe.labels or c[0] in idle]
    for t, status, clean, raw, imu in pipe.kept[::step]:
        for block, label, start, stop, rep in cues:
            if start + 1 + WINDOW / 256 <= t <= stop:
                y = pipe.labels.index(label) if label in pipe.labels else 0
                row = (clean, raw, imu, status == "ok", y, t, rep, block, status)
                for key, value in zip(data, row):
                    data[key].append(value)
    out = {k: np.asarray(v) for k, v in data.items()}
    if not len(out["y_label"]):
        out.update(X_eeg=np.empty((0, 4, WINDOW)), X_raw=np.empty((0, 4, WINDOW)),
                   X_imu=np.empty((0, 6, IMU_FS)), ok=np.empty(0, bool), y_label=np.empty(0, int))
    return out


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}
