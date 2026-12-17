from muse_mycobot.control.gate import MotionGate
from muse_mycobot.control.two_key import Action, Confirmation, TwoKeyGate
from muse_mycobot.types import DecoderResult, Intent, SignalQuality

REQUEST, IDLE = Intent.REQUEST_DEMO_POSE, Intent.NO_COMMAND


def window(at, intent=REQUEST, quality=SignalQuality.VALID):
    score = 0.9 if intent == REQUEST else 0.2
    return DecoderResult(intent, score, quality, at)


def gate(confirmation, window_s=3.0):
    motion = MotionGate(cooldown_s=3.0)
    motion.arm_demo()
    return TwoKeyGate(motion, confirmation, window_s)


def stages(events):
    return [(e.stage, e.action) for e in events]


def test_condition_a_runs_directly():
    g = gate(Confirmation.NONE)
    assert stages(g.on_window(window(1), now=1.05)) == [("DIRECT", Action.RUN)]


def test_condition_c_needs_a_clench_inside_the_window():
    g = gate(Confirmation.CLENCH)
    assert stages(g.on_window(window(1), now=1.05)) == [("SELECTED", Action.NONE)]
    assert g.on_window(window(2, IDLE), now=2.05) == []
    events = g.on_clench(onset_s=2.4, now=2.45)
    assert stages(events) == [("CONFIRMED", Action.RUN)]
    assert not g.pending


def test_condition_c_rejects_unprompted_late_and_early_clenches():
    g = gate(Confirmation.CLENCH)
    assert g.on_clench(0.5, now=0.55)[0].reason == "clench_without_selection"
    g.on_window(window(1), now=1.05)
    assert g.on_clench(0.9, now=1.1)[0].reason == "clench_before_selection"
    assert g.pending
    g.on_window(window(2, IDLE), now=2.05)
    g.on_window(window(3, IDLE), now=3.05)
    events = g.check_timeout(now=4.2)
    assert stages(events) == [("EXPIRED", Action.NONE)]
    assert g.on_clench(4.1, now=4.25)[0].reason == "clench_without_selection"


def test_condition_b_needs_idle_then_the_neural_state_again():
    g = gate(Confirmation.NEURAL)
    g.on_window(window(1), now=1.05)
    assert g.on_window(window(2), now=2.05) == []  # still holding: not a confirmation
    assert g.on_window(window(3, IDLE), now=3.05) == []
    # Too late: the window closed at t=4, so this request starts a new selection.
    assert stages(g.on_window(window(4), now=4.05)) == [
        ("EXPIRED", Action.NONE), ("SELECTED", Action.NONE)]
    g.on_window(window(5, IDLE), now=5.05)
    # The selection's cooldown blocks this request, but it still confirms.
    assert stages(g.on_window(window(6), now=6.05)) == [("CONFIRMED", Action.RUN)]
    assert g.last_result.reason == "cooldown"


def test_signal_fault_stops_and_clears_a_pending_selection():
    g = gate(Confirmation.CLENCH)
    g.on_window(window(1), now=1.05)
    events = g.on_window(window(2, IDLE, SignalQuality.FLAT), now=2.05)
    assert stages(events) == [("STOP", Action.STOP)]
    assert not g.pending
    assert g.on_clench(2.3, now=2.35)[0].reason == "clench_without_selection"


def test_manual_stop_clears_pending():
    g = gate(Confirmation.CLENCH)
    g.on_window(window(1), now=1.05)
    assert stages(g.manual_stop()) == [("STOP", Action.STOP)]
    assert not g.pending
