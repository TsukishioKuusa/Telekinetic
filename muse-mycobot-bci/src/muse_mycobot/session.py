"""The live loop: EEG stream -> decoder, clench and blink detectors -> two-key gate -> arm.

Every window, clench and gate event is printed and written to a JSON-lines
event log, so sessions in different conditions can be compared afterwards.
"""

import json
import time
from pathlib import Path

from muse_mycobot.acquisition.stream import WindowAssembler
from muse_mycobot.control.two_key import KeyEvent, TwoKeyGate
from muse_mycobot.decoding.blink import BlinkDetector
from muse_mycobot.decoding.clench import ClenchDetector
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.sound import beep
from muse_mycobot.types import Intent

# What the wearer did, in words, for the live printout (the log keeps the intent).
EYES = {Intent.NO_COMMAND: "mở mắt", Intent.REQUEST_DEMO_POSE: "NHẮM MẮT"}


class EventLog:
    def __init__(self, path: Path | None, clock=time.monotonic, log=print):
        self.clock = clock  # run_session switches it to the stream's clock
        self.log = log
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("x", encoding="utf-8")

    def write(self, kind: str, text: str, **fields) -> None:
        self.log(text)
        if self._file is not None:
            record = {"t": round(self.clock(), 4), "event": kind, **fields}
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


def run_session(
    source,
    two_key: TwoKeyGate,
    decoder: AlphaDecoder,
    detector: ClenchDetector,
    link,
    command: str,
    seconds: float,
    events: EventLog,
    sample_rate_hz: int = 256,
    read_timeout_s: float = 0.2,
    allow_motion: bool = True,
    blinker: BlinkDetector | None = None,
) -> dict:
    """Run until ``seconds`` have passed; return counts of what happened.

    With ``allow_motion`` False (practice), both keys work as usual but a
    confirmed command is only printed: nothing is sent to the arm. ``blinker``
    feeds blinks to the gate, for combos.
    """
    assembler = WindowAssembler(sample_rate_hz)
    counts = {"windows": 0, "selections": 0, "runs": 0, "practice_runs": 0,
              "clenches": 0, "blinks": 0, "stops": 0}

    def handle(key_events: list[KeyEvent]) -> None:
        for event in key_events:
            # A beep on SELECTED tells a wearer with closed eyes to give key 2 now.
            if event.stage == "SELECTED":
                beep()
                text = (f"\a  -> SELECTED: key 1 detected. Give key 2 within "
                        f"{two_key.confirm_window_s:g}s only if you meant to run the command")
            elif event.stage == "GESTURE":
                text = f"  -> combo so far: {event.reason}"
            else:
                text = f"  -> {event.stage} {event.reason}"
            run_command = event.command or command
            events.write("key", text, stage=event.stage, reason=event.reason,
                         **({"command": event.command} if event.command else {}))
            if event.stage == "SELECTED":
                counts["selections"] += 1
            elif event.stage == "STOP":
                counts["stops"] += 1
                link.stop()
                if not two_key.gate.armed:
                    events.write("info", "  gate disarmed: restart the session to arm it again")
            elif event.stage == "RUN" and not allow_motion:
                counts["practice_runs"] += 1
                events.write("robot", f"  PRACTICE: both keys OK, would run {run_command} "
                             "(not sent: add --arm to move the arm)",
                             command=run_command, practice=True)
            elif event.stage == "RUN":
                if link.send(run_command):
                    counts["runs"] += 1
                    events.write("robot", f"  sent {run_command} to the arm",
                                 command=run_command)
                else:
                    events.write("robot", "  arm still busy: request ignored",
                                 command=run_command)

    try:
        source.start()
        clock = source.clock
        events.clock = clock
        start = clock()  # printed times count from here; the log keeps raw times
        end = start + seconds
        while clock() < end:
            chunk = source.read(read_timeout_s)
            now = clock()
            if chunk is not None:
                assembler.push(chunk)
            for window in assembler.pop_ready(now):
                decoded = decoder.decode(window)
                counts["windows"] += 1
                key_events = two_key.on_window(decoded, now)
                verdict = two_key.last_decision
                events.write(
                    "window",
                    f"t={decoded.window_timestamp_s - start:7.2f}s score={decoded.score:.3f} "
                    f"{EYES[decoded.intent]} {decoded.signal_quality.value} "
                    f"gate={verdict.decision.value}/{verdict.reason}",
                    score=round(decoded.score, 4), intent=decoded.intent.value,
                    quality=decoded.signal_quality.value,
                    decision=verdict.decision.value, reason=verdict.reason,
                )
                handle(key_events)
            if chunk is not None:
                for onset in detector.push(chunk):
                    counts["clenches"] += 1
                    events.write("clench", f"t={onset - start:7.2f}s jaw clench",
                                 onset=round(onset, 4))
                    handle(two_key.on_clench(onset, now))
                ends, detector.offsets = detector.offsets, []
                for released in ends:
                    handle(two_key.on_clench_end(released, now))
                for blink in blinker.push(chunk) if blinker else []:
                    counts["blinks"] += 1
                    events.write("blink", f"t={blink - start:7.2f}s blink",
                                 onset=round(blink, 4))
                    handle(two_key.on_blink(blink, now))
            handle(two_key.check(now))
            for reply in link.replies():
                events.write("robot", f"  arm: {reply.get('status')} {reply.get('reason')}",
                             **{k: reply.get(k) for k in ("seq", "status", "reason")})
            if not link.alive:
                raise RuntimeError("lost the connection to the Pi; the Pi stops the arm")
    except KeyboardInterrupt:
        events.write("info", "manual stop (Ctrl+C)")
        handle(two_key.manual_stop())
    except BaseException:
        link.stop()
        raise
    finally:
        source.stop()
        link.close()
        events.write("summary", "summary: " + ", ".join(f"{k}={v}" for k, v in counts.items()),
                     **counts)
        events.close()
    return counts


def default_log_path(condition: str) -> Path:
    return Path("logs") / time.strftime(f"session-%Y%m%d-%H%M%S-{condition}.jsonl")
