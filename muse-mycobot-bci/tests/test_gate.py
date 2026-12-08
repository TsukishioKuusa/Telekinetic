from muse_mycobot.control.gate import Decision, MotionGate
from muse_mycobot.types import DecoderResult, Intent, SignalQuality


def result(intent=Intent.REQUEST_DEMO_POSE, score=0.9, quality=SignalQuality.VALID, at=1):
    return DecoderResult(intent, score, quality, at)


def test_gate_is_disarmed_and_requires_explicit_arm():
    gate = MotionGate()
    blocked = gate.process(result(), now=1)[0]
    assert blocked.decision == Decision.BLOCKED
    assert blocked.reason == "demo_not_armed"
    gate.arm_demo()
    assert gate.process(result(), now=1)[0].decision == Decision.ACCEPTED


def test_gate_rejects_low_score_and_allowlist_violations():
    gate = MotionGate(cooldown_s=0)
    gate.arm_demo()
    assert gate.process(result(score=0.1), now=1)[0].reason == "score_below_threshold"
    assert gate.process(result(intent="UNRECOGNIZED"), now=2)[0].reason == "intent_not_allowlisted"


def test_gate_suppresses_duplicate_and_enforces_cooldown():
    gate = MotionGate(cooldown_s=3)
    gate.arm_demo()
    assert gate.process(result(at=1), now=1)[0].decision == Decision.ACCEPTED
    assert gate.process(result(at=2), now=2)[0].reason == "duplicate_request"
    idle = result(intent=Intent.NO_COMMAND, at=2.5)
    gate.process(idle, now=2.5)
    assert gate.process(result(at=3), now=3)[0].reason == "cooldown"
    assert gate.process(result(at=4), now=4)[0].decision == Decision.ACCEPTED


def test_timeout_and_signal_fault_stop_and_require_rearming():
    gate = MotionGate(freshness_timeout_s=1, cooldown_s=100)
    gate.arm_demo()
    assert gate.process(result(at=1), now=1)[0].decision == Decision.ACCEPTED
    stopped = gate.check_timeout(2.1)[0]
    assert (stopped.decision, stopped.reason) == (Decision.STOP, "stream_timeout")
    assert gate.process(result(at=2.2), now=2.2)[0].reason == "demo_not_armed"

    gate.arm_demo()
    stopped = gate.process(result(quality=SignalQuality.FLAT, at=3), now=3)[0]
    assert (stopped.decision, stopped.reason) == (Decision.STOP, "signal_fault")
    assert gate.manual_stop() == []


def test_manual_stop_is_independent_of_cooldown_and_requires_rearming():
    gate = MotionGate(cooldown_s=100)
    gate.arm_demo()
    assert gate.process(result(at=1), now=1)[0].decision == Decision.ACCEPTED
    stop = gate.manual_stop()[0]
    assert stop.decision == Decision.STOP
    assert stop.reason == "manual_stop"
    assert gate.process(result(at=2), now=2)[0].reason == "demo_not_armed"
    gate.arm_demo()
    assert gate.process(result(at=3), now=3)[0].reason == "cooldown"


def test_nonfinite_result_fails_closed():
    gate = MotionGate()
    gate.arm_demo()
    stopped = gate.process(result(score=float("nan")), now=1)[0]
    assert (stopped.decision, stopped.reason) == (Decision.STOP, "invalid_result")
