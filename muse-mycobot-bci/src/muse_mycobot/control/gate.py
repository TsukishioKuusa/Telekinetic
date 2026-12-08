from dataclasses import dataclass
from enum import StrEnum
import math

from muse_mycobot.types import DecoderResult, Intent, SignalQuality


class Decision(StrEnum):
    ACCEPTED = "ACCEPTED"
    BLOCKED = "BLOCKED"
    WITHHELD = "WITHHELD"
    STOP = "STOP"


@dataclass(frozen=True)
class GateResult:
    intent: Intent
    decision: Decision
    reason: str


class MotionGate:
    def __init__(
        self,
        freshness_timeout_s: float = 2.5,
        cooldown_s: float = 3.0,
        score_threshold: float = 0.35,
    ):
        if (
            not math.isfinite(freshness_timeout_s)
            or not math.isfinite(cooldown_s)
            or freshness_timeout_s <= 0
            or cooldown_s < 0
        ):
            raise ValueError("freshness timeout must be positive and cooldown nonnegative")
        if not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be between 0 and 1")
        self.freshness_timeout_s = freshness_timeout_s
        self.cooldown_s = cooldown_s
        self.score_threshold = score_threshold
        self.armed = False
        self.last_window_time: float | None = None
        self.last_request_time: float | None = None
        self.last_intent: Intent | None = None

    def arm_demo(self) -> None:
        self.armed = True
        self.last_window_time = None
        self.last_intent = None

    def _stop(self, reason: str) -> list[GateResult]:
        was_armed = self.armed
        self.armed = False
        self.last_window_time = None
        self.last_intent = None
        if was_armed:
            return [GateResult(Intent.NO_COMMAND, Decision.STOP, reason)]
        return []

    def check_timeout(self, now: float) -> list[GateResult]:
        if not math.isfinite(now):
            return self._stop("invalid_clock")
        if (
            self.last_window_time is not None
            and now - self.last_window_time > self.freshness_timeout_s
        ):
            return self._stop("stream_timeout")
        return []

    def manual_stop(self) -> list[GateResult]:
        return self._stop("manual_stop")

    def process(self, result: DecoderResult, now: float) -> list[GateResult]:
        timed_out = self.check_timeout(now)
        if timed_out:
            return timed_out
        if (
            not math.isfinite(result.score)
            or not math.isfinite(result.window_timestamp_s)
        ):
            stopped = self._stop("invalid_result")
            return stopped or [
                GateResult(result.intent, Decision.BLOCKED, "invalid_result")
            ]
        if result.signal_quality != SignalQuality.VALID:
            stopped = self._stop("signal_fault")
            return stopped or [
                GateResult(result.intent, Decision.BLOCKED, "signal_fault")
            ]
        if result.window_timestamp_s > now:
            stopped = self._stop("future_window")
            return stopped or [
                GateResult(result.intent, Decision.BLOCKED, "future_window")
            ]
        if now - result.window_timestamp_s > self.freshness_timeout_s:
            stopped = self._stop("stale_window")
            return stopped or [
                GateResult(result.intent, Decision.BLOCKED, "stale_window")
            ]

        self.last_window_time = result.window_timestamp_s
        if result.intent == Intent.NO_COMMAND:
            self.last_intent = None
            return [GateResult(result.intent, Decision.WITHHELD, "idle")]
        if not self.armed:
            return [GateResult(result.intent, Decision.BLOCKED, "demo_not_armed")]
        if result.intent != Intent.REQUEST_DEMO_POSE:
            return [GateResult(result.intent, Decision.BLOCKED, "intent_not_allowlisted")]
        if result.score < self.score_threshold:
            return [GateResult(result.intent, Decision.BLOCKED, "score_below_threshold")]
        if result.intent == self.last_intent:
            return [GateResult(result.intent, Decision.BLOCKED, "duplicate_request")]
        if (
            self.last_request_time is not None
            and now - self.last_request_time < self.cooldown_s
        ):
            return [GateResult(result.intent, Decision.BLOCKED, "cooldown")]

        self.last_request_time = now
        self.last_intent = result.intent
        return [GateResult(result.intent, Decision.ACCEPTED, "allowlisted_request")]
