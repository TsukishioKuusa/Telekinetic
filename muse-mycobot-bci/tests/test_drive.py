import tomllib
from pathlib import Path

import numpy as np
import pytest
from synthetic import FS, T0, FakeSource, make_stream

from muse_mycobot.acquisition.imu import IMUSource
from muse_mycobot.cli import build_detector, build_parser, load_config, run_head_drive
from muse_mycobot.control.arm_api_link import ArmApiLink
from muse_mycobot.control.gate import MotionGate
from muse_mycobot.control.steering import HeadSteering
from muse_mycobot.control.two_key import Condition, TwoKeyGate
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.drive import run_drive
from muse_mycobot.session import EventLog

CONFIG = str(Path(__file__).parents[1] / "configs" / "dry_run.toml")
STEERING = tomllib.loads(Path(CONFIG).read_text())["drive"]["steering"]


def gravity(right=0.0, up=0.0):
    """Acceleration of a head tilted by these degrees (X forward, Y left, Z up)."""
    r, u = np.radians([right, up])
    return np.array([np.sin(u), np.cos(u) * np.sin(r), np.cos(u) * np.cos(r)])


class FakeIMU:
    """52 Hz head data that follows the EEG source's clock. poses: (from_s, right, up)."""

    def __init__(self, source, poses, lost_after=None):
        self.source, self.poses, self.lost_after = source, poses, lost_after
        self.next = T0

    def start(self, source_id, clock=None):
        self.source_id = source_id

    def show(self, steering, state):
        pass

    def stop(self):
        pass

    def read(self):
        rows = []
        while self.next <= self.source.clock():
            t = self.next - T0
            self.next += 1 / 52
            if self.lost_after is None or t < self.lost_after:
                pose = [p for p in self.poses if p[0] <= t][-1]
                rows.append((self.next - 1 / 52, gravity(pose[1] + 6, pose[2] - 15)))
        return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows])) if rows else None


class FakeArm:
    def __init__(self, source, angles=(0,) * 6, step_s=1.0, status="done", overshoot=1.0):
        self.source, self.step_s, self.status = source, step_s, status
        self.log, self.until, self.alive = [], None, True
        self.real, self.overshoot = list(angles), overshoot

    def angles(self):
        return list(self.real)

    def move_joint(self, joint, delta):
        self.real[joint - 1] += delta * self.overshoot
        assert self.until is None, "a step was sent before the last one finished"
        self.until = self.source.clock() + self.step_s
        self.log.append((round(self.source.clock() - T0, 2), joint, delta))
        return True

    def send(self, command):
        assert self.until is None
        self.until = self.source.clock() + 3.0
        self.log.append((round(self.source.clock() - T0, 2), "run", command))
        return True

    def replies(self):
        if self.until is None or self.source.clock() < self.until:
            return []
        self.until = None
        return [{"status": self.status, "reason": "x", "angles": list(self.real)}]

    def stop(self):
        self.until = None
        self.log.append((round(self.source.clock() - T0, 2), "stop"))

    def close(self):
        pass

    @property
    def steps(self):
        return [e for e in self.log if e[1] not in ("stop", "run")]

    @property
    def commands(self):
        return [e[2] for e in self.log if e[1] == "run"]

    @property
    def stops(self):
        return [e[0] for e in self.log if e[1] == "stop"]


def drive(poses, seconds=30, clench=(9.0,), arm=True, lost_after=None, edit=None, max_drive_s=15.0,
          **arm_options):
    times, samples = make_stream(seconds, alpha=[(6, 8)], clench=clench)
    if edit:
        edit(samples)
    source = FakeSource(times, samples)
    source.name = "MuseX"
    link = FakeArm(source, **arm_options) if arm else None
    lines = []
    counts = run_drive(
        source, FakeIMU(source, poses, lost_after),
        TwoKeyGate(_armed(), Condition.CLENCH, 3.0), AlphaDecoder(0.35),
        build_detector(load_config(CONFIG)), HeadSteering(**STEERING), link, seconds,
        EventLog(None, log=lines.append), max_drive_s=max_drive_s)
    return counts, link, "\n".join(lines)


def _armed():
    gate = MotionGate(2.5, 3.0, 0.35)
    gate.arm_demo()
    return gate


@pytest.mark.parametrize("right, up, joint, sign", [
    (-25, 0, 1, 1), (25, 0, 1, -1), (0, -25, 2, -1)])
def test_a_tilt_moves_the_matching_joint(right, up, joint, sign):
    counts, arm, _ = drive([(0, 0, 0), (13, right, up), (16, 0, 0)])
    assert counts["drives"] == 1 and arm.steps
    assert all(j == joint and d * sign > 0 for _, j, d in arm.steps)
    assert all(13 < t < 16.4 for t, *_ in arm.steps)  # level head: arm still


def test_more_tilt_gives_a_bigger_step_up_to_the_cap():
    steering = HeadSteering(**STEERING)
    sizes = []
    for tilt in (16, 25, 34, 80):
        steering._times = np.empty(0)
        steering._acc = np.empty((0, 3))
        steering.neutral = np.zeros(2)
        steering.push(np.arange(20) / 52, np.tile(gravity(right=-tilt), (20, 1)))
        sizes.append(steering.steer().delta_deg)
    assert sizes == sorted(sizes) and sizes[0] < 2.5 and sizes[-1] == 5.0


def test_nothing_moves_without_both_keys():
    assert not drive([(0, 0, 0), (10, -30, 0)], clench=())[1].steps


def test_a_clench_stops_the_drive_at_once():
    _, arm, text = drive([(0, 0, 0), (12, -30, 0)], clench=(9.0, 15.0))
    assert arm.steps and 15 < arm.stops[0] < 15.6
    assert all(t < arm.stops[0] for t, *_ in arm.steps)
    assert "bạn đã nghiến răng" in text


def test_the_time_limit_ends_the_drive():
    _, arm, text = drive([(0, 0, 0), (12, -30, 0)], max_drive_s=5.0)
    assert arm.steps and arm.steps[-1][0] <= arm.stops[0] < 16.5
    assert "hết thời gian một lượt lái" in text


def test_losing_head_data_stops_the_arm():
    _, arm, _ = drive([(0, 0, 0), (12, -30, 0)], lost_after=14.0)
    assert arm.steps and 14.4 < arm.stops[0] < 14.8
    assert arm.steps[-1][0] < arm.stops[0]


def test_lost_eeg_stops_the_arm_and_ends_the_program():
    def lose(samples):
        samples[:, 15 * FS:15 * FS + 40] = np.nan
    _, arm, text = drive([(0, 0, 0), (12, -30, 0)], edit=lose)
    assert 15 < arm.stops[0] < 16.3 and arm.steps[-1][0] < arm.stops[0]
    assert "hãy chạy lại" in text


def test_an_arm_refusal_ends_the_drive():
    _, arm, _ = drive([(0, 0, 0), (12, -30, 0)], status="rejected")
    assert len(arm.steps) == 1 and arm.stops


def test_a_moving_head_never_becomes_the_neutral_pose():
    poses = [(0, 0, 0)] + [(9 + i * 0.3, 30 * (-1) ** i, 0) for i in range(60)]
    counts, arm, text = drive(poses)
    assert counts["drives"] == 0 and not arm.steps and "đầu chưa giữ yên" in text


def test_the_joint_range_is_kept_and_leaning_back_is_refused():
    _, arm, text = drive([(0, 0, 0), (12, -40, 0)], angles=(52, 0, 0, 0, 0, 0))
    assert 52 + sum(d for *_, d in arm.steps) <= 60 and "giới hạn" in text
    assert text.count("giới hạn") == 1
    assert not drive([(0, 0, 0), (12, 0, 30)])[1].steps  # upright: chin up does nothing


def test_an_arm_that_is_not_upright_is_not_steered():
    counts, arm, _ = drive([(0, 0, 0), (12, -30, 0)], angles=(0, 0, 90, 0, 0, 0))
    assert counts["drives"] == 0 and not arm.steps


def test_practice_prints_directions_and_contacts_no_arm(capsys, tmp_path, monkeypatch):
    def forbidden(*_args, **_kw):
        raise AssertionError("practice must not contact the arm")
    monkeypatch.setattr("muse_mycobot.cli.ArmApiLink", forbidden)
    args = build_parser().parse_args(["drive", "--config", CONFIG, "--threshold", "0.35",
                                      "--seconds", "20", "--log", str(tmp_path / "x.jsonl")])
    times, samples = make_stream(20, alpha=[(6, 8)], clench=[9])
    source = FakeSource(times, samples)
    source.name = "MuseX"
    imu = FakeIMU(source, [(0, 0, 0), (13, -25, 0), (15, 0, -25)])
    assert run_head_drive(args, source=source, imu=imu) == 0
    out = capsys.readouterr().out
    assert "TRÁI" in out and "CÚI XUỐNG" in out and "[TẬP, không gửi]" in out


def test_move_joint_refuses_big_steps():
    link = ArmApiLink("http://x/api", {}, http=lambda *a: (200, {"busy": False}))
    for joint, delta in ((1, 6.5), (0, 1), (7, 1), (1, float("nan"))):
        with pytest.raises(ValueError):
            link.move_joint(joint, delta)


def test_missing_acc_stream_says_what_to_restart():
    class Lsl:
        @staticmethod
        def resolve_bypred(query, timeout):
            assert "ACC" in query and "MuseX" in query
            return []
    with pytest.raises(RuntimeError, match="restart muse-eeg/start_lsl.py"):
        IMUSource(lsl=Lsl).start("MuseX")


def test_an_arm_that_overshoots_every_step_still_stays_near_its_range():
    # as on 28/12: each step went further than asked, and adding up the steps missed it
    _, arm, text = drive([(0, 0, 0), (12, 0, 30)], angles=(0, -14, 0, 0, 0, 0), overshoot=1.4)
    assert len(arm.steps) >= 2 and "giới hạn" in text
    assert arm.real[1] <= 2 + 0.4 * 5  # at most one step's overshoot
