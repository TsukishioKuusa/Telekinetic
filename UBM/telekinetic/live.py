"""Live runner and guided recorder."""
import csv
import json
import threading
import time
from datetime import datetime

import numpy as np

from . import CHANNELS, FS, ROOT
from .dsp import StreamFilter, design, raw_problem
from .fusion import MODES
from .protocol import CONFIRM, TEXT, save_recording

STREAM_TIMEOUT = 1.0
MODE_LETTER = {mode: letter for letter, mode in MODES.items()}
NAMES = dict(left="QUAY TRÁI", right="QUAY PHẢI")
REASON = dict(ok="sạch", head_motion="cử động đầu", no_imu="không có IMU", jaw="cắn hàm",
              missing="thiếu mẫu", flat="điện cực hở", clipping="chạm trần")


class LslOutput:
    """Publish the results: clean EEG, and commands as JSON text markers."""

    def __init__(self):
        import pylsl
        info = pylsl.StreamInfo("Telekinetic-Clean", "EEG-Clean", 4, FS, "float32", "telekinetic-clean")
        channels = info.desc().append_child("channels")
        for name in CHANNELS:
            node = channels.append_child("channel")
            node.append_child_value("label", name)
            node.append_child_value("unit", "microvolts")
        self.clean = pylsl.StreamOutlet(info)
        self.command = pylsl.StreamOutlet(pylsl.StreamInfo(
            "Telekinetic-Command", "Markers", 1, 0, "string", "telekinetic-command"))

    def push(self, out, actions):
        if len(out.t):
            self.clean.push_chunk(out.clean.tolist(), out.t.tolist())
        for command in out.commands:
            message = dict(command, command=actions[command["label"]])
            self.command.push_sample([json.dumps(message)], command["t"])


def tones(*pairs):
    """Play (frequency, milliseconds) tones without holding up the EEG loop."""
    def play():
        try:
            import winsound
            for frequency, length in pairs:
                winsound.Beep(frequency, length)
        except (ImportError, RuntimeError):
            print("\a", end="", flush=True)
    threading.Thread(target=play, daemon=True).start()


def announce(event, labels, mode, sound=True):
    """Ask the wearer, or tell them what happened."""
    name = NAMES.get(event["label"], event["label"])
    play = tones if sound else (lambda *pairs: None)
    if event["kind"] == "ask":
        how = "CẮN HÀM để đồng ý" if mode == "jaw" else "nghĩ tiếp để đồng ý"
        print(f"\n??? {name}? ({event['confidence']:.0%})  ->  {how}", flush=True)
        play(*[(700, 120)] * labels.index(event["label"]))  # one beep per task number
    elif event["kind"] == "command":
        print(f"\n>>> LỆNH: {name}", flush=True)
        play((900, 90), (1300, 160))
    else:
        reason = dict(timeout="không xác nhận", cancel="tín hiệu bị nhiễu hoặc đầu cử động")[event["kind"]]
        print(f"\n--- bỏ qua {name}: {reason}", flush=True)
        play((350, 200))


shown = [0.0]  # when the status line was last printed


def run_live(source, pipe, arm, duration=None, lsl=True, cues=None, sound=True):
    """Main loop. Writes logs/live_*_clean.csv and logs/live_*_events.jsonl while running.

    With cues it is a study session: instructions are shown while the pipeline runs, and the
    raw data are returned for saving.
    """
    folder = ROOT / "logs"
    folder.mkdir(exist_ok=True)
    stem = folder / datetime.now().strftime("live_%Y%m%d_%H%M%S")
    outlet = LslOutput() if lsl else None
    began = last_data = time.monotonic()
    lost, finished = False, cues is None
    status, all_events, parts, done = {}, [], [], []
    schedule = iter(cues or ())
    current, cue_end = None, source.clock() + 3 if cues else None
    mode = pipe.dialogue.mode
    with open(f"{stem}_clean.csv", "w", newline="") as table, \
            open(f"{stem}_events.jsonl", "w", encoding="utf-8") as events:
        writer = csv.writer(table)
        writer.writerow(("t", *CHANNELS))

        def log(kind, **values):
            events.write(json.dumps(dict(kind=kind, **values)) + "\n")
            events.flush()

        def handle(event):
            log(**event)
            all_events.append(event)
            announce(event, pipe.labels, mode, sound)
            if event["kind"] == "command":
                arm.act(event["label"])
            elif event["kind"] == "ask" and hasattr(source, "answer") and mode == "jaw" \
                    and current and current[0] == event["label"]:
                source.answer(event["t"])

        try:
            while duration is None or time.monotonic() - began < duration:
                if cue_end is not None and source.clock() >= cue_end:
                    if current:
                        done.append((current[0], cue_end - current[1], cue_end, current[2]))
                    current = next(schedule, None)
                    if current is None:
                        finished = True
                        break
                    cue_end += current[1]
                    # Thoughts and questions of the last trial must not count for this one.
                    for event in pipe.dialogue.cancel(source.clock()):
                        handle(event)
                    text = TEXT[current[0]] + (CONFIRM[MODE_LETTER[mode]] if current[0] in pipe.labels[1:] else "")
                    print(f"\n[{len(done) + 1}/{len(cues)}] {text}", flush=True)
                    if sound:
                        tones((1100, 100), (1100, 100))
                data = source.poll()
                if data is None:
                    break
                if cues:
                    parts.append(data)
                eeg, eeg_t, imu, imu_t = data
                if len(imu_t):
                    pipe.push_imu(imu, imu_t)
                if not len(eeg_t):
                    if not lost and time.monotonic() - last_data > STREAM_TIMEOUT:
                        lost = True
                        arm.stop()
                        log("stream_lost")
                        for event in pipe.reset():  # a question must not survive a lost stream
                            handle(event)
                        print("\nMất tín hiệu EEG, đang chờ...", flush=True)
                    continue
                last_data, lost = time.monotonic(), False
                out = pipe.push_eeg(eeg, eeg_t)
                if outlet:
                    outlet.push(out, pipe.cfg["tasks"])
                for t, row in zip(out.t, out.clean):
                    writer.writerow([f"{t:.5f}"] + ["" if np.isnan(v) else f"{v:.3f}" for v in row])
                for d in out.decisions:
                    log("decision", t=d.t, status=d.status, probs=d.probs, jaw_z=round(d.jaw_z, 2),
                        motion=round(d.motion, 2), pending=d.pending)
                    status[d.status] = status.get(d.status, 0) + 1
                for t in out.jaw_onsets:
                    log("jaw", t=t)
                for event in out.events:
                    handle(event)
                if out.decisions and time.monotonic() - shown[0] > 0.2:
                    shown[0] = time.monotonic()
                    d = out.decisions[-1]
                    probs = "  ".join(f"{k} {'--' if d.probs is None else format(d.probs[i], '.2f'):>4}"
                                      for i, k in enumerate(pipe.labels))
                    print(f"\r{REASON[d.status]:<14} {probs}  | hàm z={d.jaw_z:6.1f}  đầu={d.motion:5.2f}  ",
                          end="", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            arm.stop()
    print(f"\nĐã lưu {stem}_clean.csv và {stem.name}_events.jsonl")
    return dict(events=all_events, status=status, stem=str(stem), parts=parts, cues=done, finished=finished)


def wait_for_contact(source, config, hold_s=3):
    """Block until all four electrodes and the IMU have been good for a few seconds."""
    print("Kiểm tra tiếp xúc: ngồi yên, thả lỏng hàm.", flush=True)
    filt = StreamFilter(design(config["eeg"]["band_hz"], config["eeg"]["line_hz"]), 4)
    raw, clean = np.empty((0, 4)), np.empty((0, 4))
    good_since, shown, imu_at = None, 0, 0
    while True:
        data = source.poll()
        if data is None:
            raise RuntimeError("Nguồn dữ liệu đã kết thúc.")
        eeg, _, _, imu_t = data
        now = time.monotonic()
        if len(imu_t):
            imu_at = now
        if len(eeg):
            raw = np.vstack((raw, eeg))[-FS:]
            clean = np.vstack((clean, filt.push(eeg)))[-FS:]
        if now - shown < 0.5:
            continue
        shown = now
        bad = [] if now - imu_at < 1 else ["IMU"]
        for c, name in enumerate(CHANNELS):
            values = clean[np.isfinite(clean[:, c]), c]
            if len(raw) < FS or raw_problem(raw[:, c:c + 1]) or len(values) < FS // 2 or values.std() > 100:
                bad.append(name)
        print("\r" + (f"Chưa ổn: {', '.join(bad)}" if bad else "Tín hiệu tốt, giữ yên...").ljust(50),
              end="", flush=True)
        if bad:
            good_since = None
        elif good_since is None:
            good_since = now
        elif now - good_since >= hold_s:
            print()
            return


def join(parts):
    """Merge polled chunks into (eeg, eeg_t, imu, imu_t)."""
    return [np.concatenate([p[i] for p in parts]) for i in range(4)]


def record(source, cues, path, **meta):
    """Play the cues and save everything that arrives. Partial data is kept on failure."""
    parts, done = [], []
    last = time.monotonic()

    def finish(target):
        return save_recording(target, *join(parts), done, synthetic=False, **meta)

    def collect(until):
        nonlocal last
        while source.clock() < until:
            data = source.poll()
            if data is None:
                raise RuntimeError("Nguồn dữ liệu đã kết thúc.")
            parts.append(data)
            if len(data[1]):
                last = time.monotonic()
            elif time.monotonic() - last > 10:
                raise RuntimeError("Mất EEG quá 10 giây khi đang ghi.")

    try:
        print("Bắt đầu sau 3 giây. Luôn mở mắt; mỗi tiếng bíp là một hướng dẫn mới.")
        collect(source.clock() + 3)
        for index, (label, seconds, rep) in enumerate(cues, 1):
            print(f"[{index}/{len(cues)}] {TEXT[label]}  ({seconds}s)", flush=True)
            start = source.clock()
            tones((1100, 100), (1100, 100))
            collect(start + seconds)
            done.append((label, start, start + seconds, rep))
        tones((700, 400))
        collect(source.clock() + 0.5)
    except BaseException:
        if done:
            print("Đã lưu phần dang dở:", finish(path.with_name(path.stem + "_partial.npz")))
        raise
    return finish(path)
