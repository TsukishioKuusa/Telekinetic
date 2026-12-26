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
    assert [c.value for c in Condition] == ["none", "neural", "clench", "combo"]


COMMANDS = {"C": "demo", "H": "wave", "B3": "grip", "B2 C": "nod"}


def combo_gate():
    motion = MotionGate(freshness_timeout_s=2.5, cooldown_s=3.0)
    motion.arm_demo()
    return TwoKeyGate(motion, Condition.COMBO, 3.0, COMMANDS)


def tick(two_key, at):
    """An eyes-open window, as the live stream sends every second."""
    return two_key.on_window(DecoderResult(IDLE, 0.1, SignalQuality.VALID, at), at)


def runs(events):
    return [(e.stage, e.command) for e in events if e.stage in ("RUN", "IGNORED", "EXPIRED")]


def test_combo_condition_needs_commands():
    with pytest.raises(ValueError):
        TwoKeyGate(MotionGate(2.5, 3.0), Condition.COMBO, 3.0)


def test_combo_one_clench_runs_its_command_after_a_quiet_second():
    two_key = combo_gate()
    assert window(two_key, 1)[0][0] == "SELECTED"
    two_key.on_clench(2.5, 2.6)
    two_key.on_clench_end(3.0, 3.1)
    assert runs(tick(two_key, 3.5)) == []  # not finished: maybe more is coming
    assert runs(tick(two_key, 4.1)) == [("RUN", "demo")]


def test_combo_held_clench_and_blink_groups():
    held = combo_gate()
    window(held, 1)
    held.on_clench(2.0, 2.1)
    tick(held, 3.0)
    assert runs(tick(held, 4.0)) == []  # still held: wait for the release
    held.on_clench_end(4.0, 4.1)  # held 2 s
    tick(held, 4.5)
    assert runs(tick(held, 5.1)) == [("RUN", "wave")]

    blinks = combo_gate()
    window(blinks, 1)
    for t in (2.0, 2.3, 2.6):
        blinks.on_blink(t, t)
    assert runs(tick(blinks, 3.7)) == [("RUN", "grip")]


def test_combo_sequence_and_blinks_caused_by_a_clench_are_dropped():
    two_key = combo_gate()
    window(two_key, 1)
    events = two_key.on_blink(2.0, 2.0) + two_key.on_blink(2.3, 2.3) + tick(two_key, 3.0)
    events += two_key.on_blink(3.3, 3.4)  # jaw artifact just before the clench
    events += two_key.on_clench(3.5, 3.6)
    events += two_key.on_blink(3.7, 3.8)  # artifact during it
    events += two_key.on_clench_end(3.9, 4.0) + tick(two_key, 4.0) + tick(two_key, 5.0)
    gestures = [e.reason for e in events if e.stage == "GESTURE"]
    assert gestures == ["B2", "B2 C"]  # the lone blink before the clench was jaw
    assert runs(events) == [("RUN", "nod")]


def test_unknown_or_missing_combo_never_runs():
    unknown = combo_gate()
    window(unknown, 1)
    unknown.on_blink(2.0, 2.0)
    unknown.on_blink(2.3, 2.3)
    assert runs(tick(unknown, 3.4)) == [("IGNORED", None)]  # B2 alone has no command

    silent = combo_gate()
    window(silent, 1)
    silent.on_blink(2.0, 2.0)  # one natural blink is not a gesture
    tick(silent, 2.5)
    assert runs(tick(silent, 4.5)) == [("EXPIRED", None)]

    natural = combo_gate()
    window(natural, 1)
    natural.on_blink(1.5, 1.5)  # natural blink, then the real combo
    natural.on_clench(2.5, 2.5)
    natural.on_clench_end(2.9, 3.0)
    assert runs(tick(natural, 4.0)) == [("RUN", "demo")]

    early = combo_gate()
    early.on_blink(0.5, 0.5)  # before key 1: not part of any combo
    assert early.on_clench(0.6, 0.6)[0].reason == "clench_without_selection"


def test_combo_that_drags_on_expires():
    two_key = combo_gate()
    window(two_key, 1)
    two_key.on_clench(2.0, 2.0)
    for t in range(2, 9):
        tick(two_key, t)
    assert runs(tick(two_key, 9.5)) == [("EXPIRED", None)]  # held past max_s


def test_longer_combos_from_the_config():
    from muse_mycobot.control.combo import ComboTracker
    triple = ComboTracker()
    triple.start(0)
    for onset in (1.0, 1.8, 2.6):
        triple.add_clench(onset)
        triple.end_clench(onset + 0.4)
    assert triple.finished(4.1) == "C C C"

    mixed = ComboTracker()
    mixed.start(0)
    for t in (1.0, 1.3, 1.6):
        mixed.add_blink(t)
    mixed.add_clench(2.4)  # within 1 s of the last blink, after the jaw guard
    mixed.end_clench(2.8)
    assert mixed.finished(3.9) == "B3 C"
