"""Two-key gate (Abstract 2): a neural selection must be confirmed within T.

Key 1 is a request accepted by ``MotionGate``. Key 2 depends on the condition:

* ``none``   (A): no key 2; an accepted request runs the command at once.
* ``neural`` (B): the wearer returns to idle, then produces the neural state
  again. Repeating eyes-closed alpha stands in for a distinct second state.
* ``clench`` (C): a jaw clench that starts after the selection.
* ``combo``: blinks and jaw clenches after the selection, read by
  ``ComboTracker``; the combo names the command (see ``commands``). A combo
  with no command is ignored, so nothing moves.

Key 2 must come within ``confirm_window_s`` of the selecting window; a combo
must start within it and end within ``combo_max_s``. Every
window still passes through ``MotionGate`` first, so a signal fault, stale data
or a stream timeout stops the arm and clears a pending selection.
"""

from dataclasses import dataclass
from enum import StrEnum

from muse_mycobot.control.combo import ComboTracker
from muse_mycobot.control.gate import Decision, MotionGate
from muse_mycobot.types import DecoderResult, Intent, SignalQuality


class Condition(StrEnum):
    NONE = "none"
    NEURAL = "neural"
    CLENCH = "clench"
    COMBO = "combo"


@dataclass(frozen=True)
class KeyEvent:
    stage: str  # RUN, STOP, SELECTED, EXPIRED, IGNORED, GESTURE
    reason: str
    command: str | None = None  # for RUN: the command a combo chose


class TwoKeyGate:
    def __init__(self, gate: MotionGate, condition: Condition, confirm_window_s: float = 3.0,
                 commands: dict[str, str] | None = None, combo: ComboTracker | None = None,
                 combo_max_s: float = 8.0, retry_unknown: bool = False):
        """``retry_unknown``: a combo without a command does not use up the selection."""
        if not confirm_window_s > 0:
            raise ValueError("confirm_window_s must be positive")
        if Condition(condition) == Condition.COMBO and not commands:
            raise ValueError("condition combo needs commands: combo -> command")
        self.commands = dict(commands or {})
        self.combo = combo or ComboTracker()
        self.combo_max_s = combo_max_s
        self.retry_unknown = retry_unknown
        self._combo_seen = ""
        self.gate = gate
        self.condition = Condition(condition)
        self.confirm_window_s = confirm_window_s
        self.selected_at: float | None = None  # data time of the selecting window
        self._seen_idle = False
        self.last_decision = None  # MotionGate's verdict on the latest window

    @property
    def deadline(self) -> float | None:
        return None if self.selected_at is None else self.selected_at + self.confirm_window_s

    def _clear(self) -> None:
        self.selected_at = None
        self._seen_idle = False

    def _stops(self, results) -> list[KeyEvent]:
        stops = [KeyEvent("STOP", r.reason) for r in results if r.decision == Decision.STOP]
        if stops:
            self._clear()
        return stops

    def _expire(self, now: float) -> list[KeyEvent]:
        if self.selected_at is None:
            return []
        if self.condition == Condition.COMBO:
            return self._combo_progress(now)
        if now > self.deadline:
            self._clear()
            return [KeyEvent("EXPIRED", "no_confirmation_in_time")]
        return []

    def _combo_progress(self, now: float) -> list[KeyEvent]:
        events = []
        so_far = self.combo.so_far()
        if so_far and so_far != self._combo_seen:
            self._combo_seen = so_far
            events.append(KeyEvent("GESTURE", so_far))
        done = self.combo.finished(now)
        if done is not None:
            command = self.commands.get(done)
            if command is None and self.retry_unknown:
                self.restart_combo(now)
                return events + [KeyEvent("IGNORED", f"combo {done} has no command")]
            self._clear()
            if command is None:
                return events + [KeyEvent("IGNORED", f"combo {done} has no command")]
            return events + [KeyEvent("RUN", f"combo {done}", command)]
        if not self.combo.started and now > self.deadline:
            self._clear()
            return events + [KeyEvent("EXPIRED", "no_combo_in_time")]
        if now > self.selected_at + self.combo_max_s:
            self._clear()
            return events + [KeyEvent("EXPIRED", "combo_too_long")]
        return events

    def restart_combo(self, now: float) -> None:
        """Forget the gestures so far; the selection stays open until its deadline."""
        self.combo.start(now)
        self._combo_seen = ""

    def confirm(self, reason: str) -> list[KeyEvent]:
        """Key 2 given outside the EEG (an open hand); needs a pending selection."""
        if self.selected_at is None:
            return []
        self._clear()
        return [KeyEvent("RUN", reason)]

    def check(self, now: float) -> list[KeyEvent]:
        """Call often: handles stream timeouts and expired selections."""
        return self._stops(self.gate.check_timeout(now)) + self._expire(now)

    def manual_stop(self) -> list[KeyEvent]:
        self._clear()
        return self._stops(self.gate.manual_stop()) or [KeyEvent("STOP", "manual_stop")]

    def on_window(self, decoded: DecoderResult, now: float) -> list[KeyEvent]:
        events = self._expire(now)
        results = self.gate.process(decoded, now)
        self.last_decision = results[0] if results else None
        stops = self._stops(results)
        if stops:
            return events + stops
        result = results[0]
        if self.selected_at is not None:
            if self.condition == Condition.NEURAL:
                events += self._neural_key2(decoded, result)
            return events
        if result.decision != Decision.ACCEPTED:
            return events
        if self.condition == Condition.NONE:
            return events + [KeyEvent("RUN", "condition_a_direct")]
        self.selected_at = decoded.window_timestamp_s
        if self.condition == Condition.COMBO:
            self.combo.start(now)
            self._combo_seen = ""
        return events + [KeyEvent("SELECTED", f"waiting_for_{self.condition.value}")]

    def _neural_key2(self, decoded: DecoderResult, result) -> list[KeyEvent]:
        if decoded.intent == Intent.NO_COMMAND:
            self._seen_idle = True
            return []
        # The selection started the gate's cooldown, so a confirming window
        # that only the cooldown blocked still counts as the second state.
        if (
            self._seen_idle
            and decoded.intent == Intent.REQUEST_DEMO_POSE
            and decoded.signal_quality == SignalQuality.VALID
            and (result.decision == Decision.ACCEPTED or result.reason == "cooldown")
        ):
            self._clear()
            return [KeyEvent("RUN", "condition_b_second_state")]
        return []

    def on_blink(self, t: float, now: float) -> list[KeyEvent]:
        if self.condition == Condition.COMBO and self.selected_at is not None:
            self.combo.add_blink(t)
        return self._expire(now)

    def on_clench_end(self, t: float, now: float) -> list[KeyEvent]:
        if self.condition == Condition.COMBO and self.selected_at is not None:
            self.combo.end_clench(t)
        return self._expire(now)

    def on_clench(self, onset_s: float, now: float) -> list[KeyEvent]:
        if self.condition == Condition.COMBO:
            if self.selected_at is None:
                return [KeyEvent("IGNORED", "clench_without_selection")]
            self.combo.add_clench(onset_s)
            return self._expire(now)
        if self.condition != Condition.CLENCH:
            return []
        events = self._expire(now)
        if self.selected_at is None:
            return events + [KeyEvent("IGNORED", "clench_without_selection")]
        if onset_s <= self.selected_at:
            return events + [KeyEvent("IGNORED", "clench_before_selection")]
        if onset_s > self.deadline:
            self._clear()
            return events + [KeyEvent("EXPIRED", "clench_too_late")]
        self._clear()
        return events + [KeyEvent("RUN", "condition_c_jaw_clench")]
