import json

import numpy as np
import pytest
from synthetic import FakeSource, make_stream

from muse_mycobot.control.gate import MotionGate
from muse_mycobot.control.robot_link import DryRunLink
from muse_mycobot.control.two_key import Condition, TwoKeyGate
from muse_mycobot.decoding.clench import ClenchDetector
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.session import EventLog, run_session


class BrokenLink(DryRunLink):
    def __init__(self):
        super().__init__(log=lambda _: None)
        self.alive = True

    def send(self, command):
        self.alive = False  # the Pi went away
        return super().send(command)


def session(condition, seconds=12, alpha=(), clench=(), armed=True, link=None, log=None,
            damage=None, allow_motion=True):
    times, samples = make_stream(seconds, alpha=alpha, clench=clench)
    if damage:
        damage(samples)
    source = FakeSource(times, samples)
    gate = MotionGate(freshness_timeout_s=2.5, cooldown_s=3.0, score_threshold=0.35)
    if armed:
        gate.arm_demo()
    link = link or DryRunLink(log=lambda _: None)
    lines = []
    counts = run_session(source, TwoKeyGate(gate, Condition(condition), 3.0), AlphaDecoder(0.35),
                         ClenchDetector(), link, "demo", seconds + 2,
                         EventLog(log, log=lines.append), allow_motion=allow_motion)
    assert source.started and source.stopped
    return link, counts, lines


@pytest.mark.parametrize("condition, alpha, clench", [
    ("none", ((5, 6),), ()),
    ("neural", ((5, 6), (7, 8)), ()),
    ("clench", ((5, 6),), (6.5,)),
])
def test_each_condition_runs_the_arm_once(condition, alpha, clench):
    link, counts, _ = session(condition, alpha=alpha, clench=clench)
    assert link.sent == ["demo"]
    assert counts["runs"] == 1


def test_without_key_2_or_without_arming_nothing_moves():
    assert session("clench", alpha=((5, 6),))[0].sent == []
    assert session("clench", alpha=((5, 6),), clench=(6.5,), armed=False)[0].sent == []
    assert session("none", clench=(4.0, 8.0))[0].sent == []


def test_a_clench_before_the_selection_does_not_confirm_it():
    link, counts, lines = session("clench", alpha=((6, 7),), clench=(5.5,))
    assert link.sent == [] and counts["clenches"] == 1
    assert any("clench_without_selection" in line for line in lines)


def test_lost_samples_stop_the_arm_and_disarm(tmp_path):
    def lose(samples):
        samples[:, 256 * 7 + 10] = np.nan

    path = tmp_path / "events.jsonl"
    link, counts, lines = session("none", alpha=((8, 9),), damage=lose, log=path)
    assert link.sent == ["stop"] and counts["stops"] == 1
    assert any("disarmed" in line for line in lines)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[-1]["event"] == "summary" and records[-1]["stops"] == 1
    assert {"window", "key", "summary"} <= {r["event"] for r in records}


def test_losing_the_pi_ends_the_session():
    with pytest.raises(RuntimeError, match="lost the connection"):
        session("none", alpha=((5, 6),), link=BrokenLink())


def test_practice_runs_both_keys_but_sends_nothing():
    link, counts, lines = session("clench", alpha=((5, 6),), clench=(6.5,), allow_motion=False)
    assert link.sent == []
    assert counts["selections"] == 1 and counts["practice_runs"] == 1 and counts["runs"] == 0
    assert any("PRACTICE" in line and "would run demo" in line for line in lines)


def test_the_printout_names_the_eyes_state():
    _, _, lines = session("clench", alpha=((5, 6),))
    windows = [line for line in lines if line.startswith("t=")]
    assert any("NHẮM MẮT" in line for line in windows)
    assert any("mở mắt" in line for line in windows)
