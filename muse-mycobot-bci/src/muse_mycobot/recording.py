"""Guided raw recording: cued blinks, eyes closed and jaw clenches, saved unprocessed.

The raw samples go to a CSV in the replay format (``elapsed_s,TP9,AF7,AF8,TP10``,
microvolts), so ``muse-mycobot replay`` and offline scripts can read it. The cue
times and what each cue asked for go to a JSON file next to it: a cue marks when
the wearer was asked to act, not when they did, so look for the event in the
seconds after it.
"""

import csv
import json
import math
import time
from pathlib import Path

from muse_mycobot.acquisition.replay import HEADERS
from muse_mycobot.sound import beep

STALL_S = 5.0


def build_script() -> list[tuple[float, str, str, bool]]:
    """(start s, label, text shown, beep) for every cue, in order."""
    script: list[tuple[float, str, str, bool]] = []
    t = 0.0

    def add(label, text, seconds, sound=True):
        nonlocal t
        script.append((t, label, text, sound))
        t += seconds

    add("intro", "Ngồi yên, hàm thả lỏng, mắt mở nhìn một điểm.", 5, sound=False)
    add("rest", "GHI: ngồi yên 30 giây, chớp mắt TỰ NHIÊN như bình thường.", 30)
    add("pause", "Tiếp theo: CHỚP 2 CÁI thật nhanh mỗi khi nghe bíp.", 4, sound=False)
    for i in range(8):
        add("blink2", f"CHỚP 2 CÁI ({i + 1}/8)", 5)
    add("pause", "Tiếp theo: CHỚP 3 CÁI thật nhanh mỗi khi nghe bíp.", 4, sound=False)
    for i in range(8):
        add("blink3", f"CHỚP 3 CÁI ({i + 1}/8)", 5)
    add("pause", "Tiếp theo: NHẮM MẮT 15 giây khi nghe bíp.", 4, sound=False)
    add("eyes_closed", "NHẮM MẮT, thả lỏng, chờ tiếng bíp mới mở.", 15)
    add("pause", "MỞ MẮT. Tiếp theo: NGHIẾN 1 CÁI dứt khoát mỗi khi nghe bíp.", 4)
    for i in range(6):
        add("clench", f"NGHIẾN 1 CÁI ({i + 1}/6)", 4)
    add("pause", "Tiếp theo: NGHIẾN GIỮ 2 giây rồi thả mỗi khi nghe bíp.", 4, sound=False)
    for i in range(4):
        add("clench_hold", f"NGHIẾN GIỮ 2 GIÂY ({i + 1}/4)", 6)
    add("end", "Xong.", 0, sound=False)
    return script


def record(source, output_dir: Path, log=print) -> Path:
    script = build_script()
    end_s = script[-1][0]
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    csv_path = output_dir / f"raw-{stamp}.csv"
    cues_path = output_dir / f"raw-{stamp}-cues.json"
    log(f"khoảng {math.ceil(end_s / 60)} phút; Ctrl+C để dừng (phần đã ghi vẫn được giữ)")

    cues_done: list[dict] = []
    pending = list(script)
    start: float | None = None
    samples_written = 0
    source.start()
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADERS)
            while pending:
                chunk = source.read(STALL_S)
                if chunk is None:
                    raise RuntimeError(f"no EEG for {STALL_S:g}s; recording stopped")
                if start is None:
                    start = float(chunk.times_s[0])
                for t, column in zip(chunk.times_s, chunk.samples_uv.T):
                    writer.writerow([f"{t - start:.5f}", *(f"{v:.3f}" for v in column)])
                samples_written += len(chunk.times_s)
                elapsed = float(chunk.times_s[-1]) - start
                while pending and elapsed >= pending[0][0]:
                    at, label, text, sound = pending.pop(0)
                    if sound:
                        beep()
                    log(text)
                    cues_done.append({"t": round(elapsed, 3), "planned_t": at,
                                      "label": label, "text": text})
    finally:
        source.stop()
        cues_path.write_text(json.dumps({
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "csv": csv_path.name,
            "channels": list(HEADERS[1:]),
            "units": "microvolts",
            "samples": samples_written,
            "complete": not pending,
            "note": "cue t = when the wearer was asked to act; the event follows within ~2 s",
            "cues": cues_done,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log(f"saved {csv_path} and {cues_path.name} ({samples_written} samples)")
    return csv_path
