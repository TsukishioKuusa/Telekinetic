"""Two-key gate: a neural selection (key 1) must be confirmed (key 2) in time.

The three study conditions of Abstract 2:

* ``none``   (A): an accepted neural request runs the pose chain directly.
* ``neural`` (B): after a selection the wearer must return to idle and then
  produce the neural state again within the window. This repeated eyes-closed
  alpha is a placeholder for a distinct second state such as mental arithmetic.
* ``clench`` (C): after a selection a jaw clench must start within the window.

Every decoded window still passes through ``MotionGate`` first, so signal
faults, stale data and stream timeouts stop the arm and clear any pending
selection whatever the condition.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

from muse_mycobot.control.gate import Decision, GateResult, MotionGate
from muse_mycobot.types import DecoderResult, Intent, SignalQuality


class Confirmation(StrEnum):
    NONE = "none"
    NEURAL = "neural"
    CLENCH = "clench"


class Action(StrEnum):
    NONE = "NONE"
    RUN = "RUN"
    STOP = "STOP"


@dataclass(frozen=True)
class KeyEvent:
    action: Action
    stage: str  # DIRECT, SELECTED, CONFIRMED, EXPIRED, IGNORED, STOP
    reason: str


class TwoKeyGate:
    def __init__(
        self,
        motion_gate: MotionGate,
        confirmation: Confirmation,
        confirm_window_s: float = 3.0,
        clench_max_age_s: float = 1.0,
    ):
        if not math.isfinite(confirm_window_s) or confirm_window_s <= 0:
            raise ValueError("confirm_window_s must be positive")
        self.motion_gate = motion_gate
        self.confirmation = Confirmation(confirmation)
        self.confirm_window_s = confirm_window_s
        self.clench_max_age_s = clench_max_age_s
        self.selected_at: float | None = None  # data time of the selecting window
        self._seen_idle = False
        self.last_result: GateResult | None = None  # motion gate verdict, for logging

    @property
    def pending(self) -> bool:
        return self.selected_at is not None

    @property
    def deadline(self) -> float | None:
        return None if self.selected_at is None else self.selected_at + self.confirm_window_s

    def _clear(self) -> None:
        self.selected_at = None
        self._seen_idle = False

    def _stops(self, results: list[GateResult]) -> list[KeyEvent]:
        stops = [r for r in results if r.decision == Decision.STOP]
        if stops:
            self._clear()
        return [KeyEvent(Action.STOP, "STOP", r.reason) for r in stops]

    def _expire(self, now: float) -> list[KeyEvent]:
        if self.pending and now > self.deadline:
            self._clear()
            return [KeyEvent(Action.NONE, "EXPIRED", "no_confirmation_in_window")]
        return []

    def check_timeout(self, now: float) -> list[KeyEvent]:
        return self._stops(self.motion_gate.check_timeout(now)) + self._expire(now)

    def manual_stop(self) -> list[KeyEvent]:
        self._clear()
        return self._stops(self.motion_gate.manual_stop()) or [
            KeyEvent(Action.STOP, "STOP", "manual_stop")
        ]

    def on_window(self, decoded: DecoderResult, now: float) -> list[KeyEvent]:
        events = self._expire(now)
        results = self.motion_gate.process(decoded, now)
        self.last_result = results[0] if results else None
        stops = self._stops(results)
        if stops:
            return events + stops
        result = results[0]

        if self.pending:
            if self.confirmation == Confirmation.NEURAL:
                return events + self._neural_confirm(decoded, result)
            return events

        if result.decision != Decision.ACCEPTED:
            return events
        if self.confirmation == Confirmation.NONE:
            return events + [KeyEvent(Action.RUN, "DIRECT", "no_confirmation_required")]
        self.selected_at = decoded.window_timestamp_s
        return events + [
            KeyEvent(Action.NONE, "SELECTED", f"waiting_for_{self.confirmation.value}")
        ]

    def _neural_confirm(self, decoded: DecoderResult, result: GateResult) -> list[KeyEvent]:
        if decoded.intent == Intent.NO_COMMAND:
            self._seen_idle = True
            return []
        # The selection itself set the motion gate's cooldown, so a confirming
        # window blocked only by that cooldown still counts.
        valid_request = (
            decoded.intent == Intent.REQUEST_DEMO_POSE
            and decoded.signal_quality == SignalQuality.VALID
            and (result.decision == Decision.ACCEPTED or result.reason == "cooldown")
        )
        if self._seen_idle and valid_request:
            self._clear()
            return [KeyEvent(Action.RUN, "CONFIRMED", "second_neural_state")]
        return []

    def on_clench(self, onset_s: float, now: float) -> list[KeyEvent]:
        if self.confirmation != Confirmation.CLENCH:
            return []
        events = self._expire(now)
        if not self.pending:
            return events + [KeyEvent(Action.NONE, "IGNORED", "clench_without_selection")]
        if onset_s <= self.selected_at:
            return events + [KeyEvent(Action.NONE, "IGNORED", "clench_before_selection")]
        if onset_s > self.deadline:
            self._clear()
            return events + [KeyEvent(Action.NONE, "EXPIRED", "clench_after_window")]
        if now - onset_s > self.clench_max_age_s:
            return events + [KeyEvent(Action.NONE, "IGNORED", "stale_clench")]
        self._clear()
        return events + [KeyEvent(Action.RUN, "CONFIRMED", "jaw_clench")]
