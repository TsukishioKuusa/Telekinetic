"""Steering session: eyes closed + key 2 start it, then the head or a hand drives the arm.

WAIT -> (key 1 + key 2) -> LEVEL (hold still: neutral pose) -> DRIVE.
Key 2 is a jaw clench (head steering) or an open hand in front of the webcam
(hand steering). DRIVE ends on a clench, a fist (hand), a time limit, stale
head or hand data, an EEG fault or an arm error; each of these also sends stop
to the arm. With combos on (hand steering), blinks and clenches after key 1 run
a named arm sequence instead (state COMBO); a hand in the picture discards
them, because raising it and opening the eyes also blink and tense muscles.
One small joint step is sent at a time and the next only after the
arm reports the last one done, so if this program dies the arm finishes at
most one step.
"""

import time

from muse_mycobot.acquisition.stream import WindowAssembler
from muse_mycobot.control.gate import Decision
from muse_mycobot.control.two_key import KeyEvent
from muse_mycobot.sound import beep

REASONS = {
    "clench": "bạn đã nghiến răng", "time_limit": "hết thời gian một lượt lái",
    "fist": "bạn đã nắm tay",
    "arm_error": "tay báo lỗi hoặc từ chối", "session_end": "hết thời gian chạy",
    "manual_stop": "Ctrl+C", "arm_not_ready": "tay đang bận hoặc chưa đứng thẳng",
}


class NoEEG:
    """Stands in for the headband when only the camera is used."""

    name = "no-eeg"
    clock = staticmethod(time.monotonic)

    def start(self) -> None:
        pass

    def read(self, timeout_s: float) -> None:
        time.sleep(timeout_s)

    def stop(self) -> None:
        pass


class HandOnlyKey:
    """Stands in for the two-key gate without EEG: key 1 always counts as given.

    The hand must still be raised or opened to start each drive.
    """

    confirm_window_s = float("inf")

    def __init__(self, clock=time.monotonic):
        self.selected_at = clock()

    def confirm(self, reason: str) -> list[KeyEvent]:
        return [KeyEvent("RUN", reason)]

    def check(self, now: float) -> list[KeyEvent]:
        return []


class PracticeStepper:
    """Stands in for the arm: a step takes as long as on the real one, nothing is sent."""

    alive = True

    def __init__(self, clock, step_s: float = 1.0):
        self.clock, self.step_s = clock, step_s
        self.steps: list[tuple[int, float]] = []
        self._until = None

    def angles(self) -> list[float]:
        return [0.0] * 6

    def move_joint(self, joint: int, delta: float) -> bool:
        if self._until is not None:
            return False
        self.steps.append((joint, delta))
        self._until = self.clock() + self.step_s
        return True

    def send(self, command: str) -> bool:
        if self._until is not None:
            return False
        self._until = self.clock() + 2 * self.step_s
        return True

    def replies(self) -> list[dict]:
        if self._until is None or self.clock() < self._until:
            return []
        self._until = None
        return [{"status": "done", "reason": "practice"}]

    def stop(self) -> None:
        self._until = None

    def close(self) -> None:
        pass


def run_drive(source, imu, two_key, decoder, detector, steering, link, seconds, events,
              max_drive_s: float = 15.0, level_timeout_s: float = 6.0,
              sample_rate_hz: int = 256, read_timeout_s: float = 0.05,
              blinker=None) -> dict:
    """``link`` None = practice: directions are printed and nothing is sent.

    ``imu`` feeds ``steering``: head acceleration or the webcam's hand positions.
    ``blinker`` turns combos on; ``two_key`` must then have condition combo.
    """
    texts = steering.texts
    reasons = REASONS | {"input_lost": texts["stale"], "not_still": texts["not_still"]}
    assembler = WindowAssembler(sample_rate_hz)
    counts = {"windows": 0, "clenches": 0, "drives": 0, "steps": 0, "stops": 0}
    if blinker is not None:
        counts |= {"blinks": 0, "combos": 0}
    practice = link is None
    locked = False  # an EEG fault disarms the gate: only a restart arms it again
    state, since, busy, shown, limited = "WAIT", 0.0, False, None, None

    def finish(reason: str) -> None:
        nonlocal state, busy, shown
        if state == "WAIT":
            return
        link.stop()
        state, busy, shown = "WAIT", False, None
        counts["stops"] += 1
        beep()
        events.write("drive", f"\a  -> DỪNG: {reasons.get(reason, reason)}. "
                     f"Muốn làm tiếp: {texts['again']}.",
                     stage="STOP", reason=reason)

    def handle(key_events, now: float) -> None:
        nonlocal state, since, locked, busy
        for event in key_events:
            if event.stage == "SELECTED":
                beep()
                events.write("key", f"\a  -> BÍP: đã nhận nhắm mắt. {texts['selected']} "
                             f"(trong {two_key.confirm_window_s:g} giây)",
                             stage=event.stage)
            elif event.stage == "RUN" and event.command:
                if not link.send(event.command):
                    events.write("robot", "  tay còn đang bận: bỏ qua combo",
                                 command=event.command)
                    continue
                state, since, busy = "COMBO", now, True
                steering.begin(now)  # a fist from now on stops the sequence
                counts["combos"] += 1
                prefix = "[TẬP, không gửi] " if practice else ""
                events.write("robot", f"  -> {prefix}{event.reason}: chạy {event.command}. "
                             "Nghiến răng hoặc nắm tay trước camera để dừng",
                             command=event.command, practice=practice)
            elif event.stage == "RUN":
                state, since = "LEVEL", now
                steering.begin(now)
                events.write("drive", f"  -> {texts['hold']}",
                             stage="LEVEL")
            elif event.stage == "STOP":
                finish(event.reason)
                locked = True
                events.write("key", f"  -> STOP {event.reason}: mất tín hiệu sóng não, "
                             "hãy chạy lại chương trình", stage="STOP", reason=event.reason)
            else:
                events.write("key", f"  -> {event.stage} {event.reason}",
                             stage=event.stage, reason=event.reason)

    try:
        source.start()
        clock = source.clock
        imu.start(source.name, clock)
        events.clock = clock
        if practice:
            link = PracticeStepper(clock)
        start = clock()
        while clock() < start + seconds and not locked:
            chunk = source.read(read_timeout_s)
            head = imu.read()
            now = clock()
            if head is not None:
                steering.push(*head)
            if chunk is not None:
                assembler.push(chunk)
                for onset in detector.push(chunk):
                    counts["clenches"] += 1
                    events.write("clench", f"t={onset - start:7.2f}s nghiến răng",
                                 onset=round(onset, 4))
                    if state in ("DRIVE", "COMBO"):
                        finish("clench")
                    elif state == "LEVEL":  # the starting clench is still going on
                        steering.begin(now)
                    elif steering.starts_on_clench or blinker is not None:
                        handle(two_key.on_clench(onset, now), now)
                ends, detector.offsets = detector.offsets, []
                for blink in blinker.push(chunk) if blinker is not None else []:
                    counts["blinks"] += 1
                    if state == "WAIT":
                        handle(two_key.on_blink(blink, now), now)
                if blinker is not None and state == "WAIT":
                    for released in ends:
                        handle(two_key.on_clench_end(released, now), now)
            if (blinker is not None and state == "WAIT" and two_key.selected_at is not None
                    and steering.in_view()):
                two_key.restart_combo(now)
            for window in assembler.pop_ready(now):
                decoded = decoder.decode(window)
                counts["windows"] += 1
                if state == "WAIT":
                    key_events = two_key.on_window(decoded, now)
                    events.write("window", f"t={decoded.window_timestamp_s - start:7.2f}s "
                                 f"score={decoded.score:.3f} {decoded.signal_quality.value}",
                                 score=round(decoded.score, 4),
                                 quality=decoded.signal_quality.value)
                    handle(key_events, now)
                else:  # driving: the EEG only has to stay healthy
                    handle([KeyEvent("STOP", result.reason)
                            for result in two_key.gate.process(decoded, now)
                            if result.decision == Decision.STOP], now)
            handle(two_key.check(now), now)
            if steering.key2(two_key.selected_at if state == "WAIT" else None):
                handle(two_key.confirm("open_hand"), now)
            if state != "WAIT" and steering.stop_reason():
                finish(steering.stop_reason())

            for reply in link.replies():
                busy = False
                if reply.get("angles"):
                    steering.measured(reply["angles"])
                if reply["status"] == "done" and state == "COMBO":
                    state = "WAIT"
                    beep()
                    events.write("robot", f"\a  -> Combo xong. Muốn làm tiếp: {texts['again']}.",
                                 status="done")
                elif reply["status"] != "done" and state in ("DRIVE", "COMBO"):
                    events.write("robot", f"  tay: {reply['status']} {reply['reason']}",
                                 status=reply["status"], reason=reply["reason"])
                    finish("arm_error")
            if not link.alive:
                raise RuntimeError("lost the connection to the arm API; at most one small step "
                                   "was still running")

            if state in ("LEVEL", "DRIVE") and steering.stale(now):
                finish("input_lost")
            if state == "LEVEL":
                if steering.find_neutral(now):
                    angles = link.angles()
                    problem = ("arm busy or angles unknown" if angles is None
                               else None if practice else steering.start_from(angles))
                    if problem:
                        events.write("robot", f"  tay chưa sẵn sàng: {problem}", reason=problem)
                        finish("arm_not_ready")
                        continue
                    state, since, shown = "DRIVE", clock(), None
                    counts["drives"] += 1
                    beep()
                    events.write("drive", f"\a  -> BÍP: ĐANG LÁI (tối đa {max_drive_s:g} giây). "
                                 + texts["how"], stage="DRIVE")
                elif now - since > level_timeout_s:
                    finish("not_still")
            if state == "DRIVE":
                if now - since > max_drive_s:
                    finish("time_limit")
                    continue
                steer = steering.steer()
                direction = steer.direction if steer else "level"
                if direction != shown:
                    shown, limited = direction, None
                    text = (f"{texts['word']} {steering.names[direction]} "
                            f"({steer.size:.{0 if steer.size > 5 else 1}f}{steering.unit})"
                            if steer else texts["level"])
                    events.write("steer", f"  {text}", direction=direction)
                if steer and not busy:
                    if not steering.in_range(steer):
                        if limited != direction:
                            limited = direction
                            events.write("steer", f"  khớp {steer.joint} đã tới giới hạn, "
                                         "hãy nghiêng ngược lại", direction="limit")
                    elif link.move_joint(steer.joint, steer.delta_deg):
                        busy = True
                        steering.sent(steer)
                        counts["steps"] += 1
                        prefix = "[TẬP, không gửi] " if practice else ""
                        events.write("robot", f"    {prefix}khớp {steer.joint} "
                                     f"{steer.delta_deg:+.1f}°", joint=steer.joint,
                                     delta=steer.delta_deg, practice=practice)
            imu.show(steering, state)
        finish("session_end")
    except KeyboardInterrupt:
        finish("manual_stop")
    except BaseException:
        if link is not None:
            link.stop()
        raise
    finally:
        source.stop()
        imu.stop()
        if link is not None:
            link.close()
        events.write("summary", "summary: " + ", ".join(f"{k}={v}" for k, v in counts.items()),
                     **counts)
        events.close()
    return counts
