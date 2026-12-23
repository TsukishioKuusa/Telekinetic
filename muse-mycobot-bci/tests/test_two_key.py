import pytest

from muse_mycobot.control.gate import MotionGate
from muse_mycobot.control.two_key import Condition, TwoKeyGate
from muse_mycobot.types import DecoderResult, Intent, SignalQuality

REQUEST, IDLE = Intent.REQUEST_DEMO_POSE, Intent.NO_COMMAND


def gate(condition, window=3.0):
    motion = MotionGate(freshness_timeout_s=2.5, cooldown_s=3.0)
    motion.arm_demo()
    return TwoKeyGate(motion, Condition(condition), window)


def window(two_key, at, intent=REQUEST, quality=SignalQuality.VALID):
    score = 0.9 if intent == REQUEST else 0.1
    return [(e.stage, e.reason) for e in
            two_key.on_window(DecoderResult(intent, score, quality, at), at)]


def test_condition_a_runs_on_key_1_alone():
    assert window(gate("none"), 1) == [("RUN", "condition_a_direct")]


def test_condition_b_needs_idle_then_the_state_again_in_time():
    two_key = gate("neural")
    assert window(two_key, 1)[0][0] == "SELECTED"
    assert window(two_key, 2) == []  # still the first state: no idle in between
    assert window(two_key, 3, IDLE) == []
    assert window(two_key, 4) == [("RUN", "condition_b_second_state")]

    late = gate("neural")
    window(late, 10)
    window(late, 11, IDLE)
    assert window(late, 14)[0] == ("EXPIRED", "no_confirmation_in_time")


def test_condition_c_needs_a_clench_after_the_selection_and_within_t():
    two_key = gate("clench")
    stage = lambda events: [(e.stage, e.reason) for e in events]
    assert stage(two_key.on_clench(0.5, 0.6)) == [("IGNORED", "clench_without_selection")]
    window(two_key, 1)
    assert stage(two_key.on_clench(0.9, 1.1)) == [("IGNORED", "clench_before_selection")]
    assert stage(two_key.on_clench(2.5, 2.6)) == [("RUN", "condition_c_jaw_clench")]

    two_key = gate("clench")
    window(two_key, 10)
    window(two_key, 12, IDLE)  # the stream stays fresh; only the window T runs out
    assert stage(two_key.check(13.1)) == [("EXPIRED", "no_confirmation_in_time")]
    assert stage(two_key.on_clench(13.2, 13.3)) == [("IGNORED", "clench_without_selection")]


@pytest.mark.parametrize("condition", ["neural", "clench"])
def test_signal_fault_stops_and_cancels_a_pending_selection(condition):
    two_key = gate(condition)
    window(two_key, 1)
    assert window(two_key, 2, quality=SignalQuality.NONFINITE) == [("STOP", "signal_fault")]
    assert two_key.selected_at is None and not two_key.gate.armed
    if condition == "clench":
        assert two_key.on_clench(2.5, 2.6)[0].reason == "clench_without_selection"


def test_stream_timeout_stops():
    two_key = gate("clench")
    window(two_key, 1)
    assert [(e.stage, e.reason) for e in two_key.check(4)] == [("STOP", "stream_timeout")]


def test_condition_names_match_the_study():
    assert [c.value for c in Condition] == ["none", "neural", "clench"]
