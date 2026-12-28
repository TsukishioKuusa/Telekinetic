import numpy as np
import pytest
from synthetic import FS, T0, FakeSource, make_stream
from test_drive import CONFIG, FakeArm, _armed

from muse_mycobot.acquisition.hand import NO_HAND, HandSource, ensure_model, hand_row, pick_hand
from muse_mycobot.cli import build_detector, build_parser, load_config, run_head_drive
from muse_mycobot.control.hand_steering import HandSteering
from muse_mycobot.control.two_key import Condition, TwoKeyGate
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.drive import run_drive
from muse_mycobot.session import EventLog

SETTINGS = load_config(CONFIG)["drive"]["hand"]
OPEN, FIST = 4, 0


class FakeCamera:
    """30 frames a second. poses: (from_s, x, y, fingers), or (from_s, None) for no hand;
    x and y are in hand lengths of 100 pixels, x to the right, y up."""

    def __init__(self, source, poses, dies_at=None):
        self.source, self.poses, self.dies_at = source, poses, dies_at
        self.next = T0

    def start(self, source_id, clock):
        assert clock is self.source.clock

    def show(self, steering, state):
        pass

    def stop(self):
        pass

    def read(self):
        rows = []
        while self.next <= self.source.clock():
            t, now = self.next - T0, self.next
            self.next += 1 / 30
            if self.dies_at is not None and t > self.dies_at:
                raise RuntimeError("the camera stopped sending pictures")
            pose = [p for p in self.poses if p[0] <= t][-1]
            rows.append((now, *(NO_HAND if pose[1] is None else
                                (640 + 100 * pose[1], 360 - 100 * pose[2], 100, pose[3]))))
        return (np.array(rows)[:, 0], np.array(rows, float)[:, 1:]) if rows else None


def drive(poses, seconds=26, clench=(), dies_at=None, edit=None, max_drive_s=15.0, **arm):
    times, samples = make_stream(seconds, alpha=[(6, 8)], clench=clench)
    if edit:
        edit(samples)
    source = FakeSource(times, samples)
    source.name = "MuseX"
    link, lines = FakeArm(source, **arm), []
    counts = run_drive(source, FakeCamera(source, poses, dies_at),
                       TwoKeyGate(_armed(), Condition.CLENCH, 5.0), AlphaDecoder(0.35),
                       build_detector(load_config(CONFIG)), HandSteering(**SETTINGS), link,
                       seconds, EventLog(None, log=lines.append), max_drive_s=max_drive_s)
    return counts, link, "\n".join(lines)


START = [(0, None), (9, 0, 0, OPEN)]


@pytest.mark.parametrize("x, y, joint, sign", [
    (-1.5, 0, 1, 1), (1.5, 0, 1, -1), (0, -1.5, 2, -1)])
def test_moving_the_hand_moves_the_matching_joint(x, y, joint, sign):
    counts, arm, _ = drive(START + [(12, x, y, OPEN), (15, 0, 0, OPEN)])
    assert counts["drives"] == 1 and arm.steps
    assert all(j == joint and d * sign > 0 for _, j, d in arm.steps)
    assert all(12 < t < 15.3 for t, *_ in arm.steps)


def test_the_hand_alone_or_the_eyes_alone_move_nothing():
    assert drive([(0, None)])[0]["drives"] == 0  # eyes only
    assert drive([(0, None), (15, 0, 0, OPEN), (17, -1.5, 0, OPEN)])[0]["drives"] == 0  # too late
    assert drive([(0, None), (9, 0, 0, FIST)] + [(12, -1.5, 0, FIST)])[0]["drives"] == 0


def test_a_hand_already_in_the_picture_is_not_key_2():
    resting = [(0, 0, 0, OPEN), (12, -1.5, 0, OPEN)]
    assert not drive(resting)[1].log  # eyes closed, but the hand was up all along
    reopened = [(0, 0, 0, OPEN), (9, 0, 0, FIST), (9.6, 0, 0, OPEN)]
    assert drive(reopened)[0]["drives"] == 1
    times, samples = make_stream(20)  # noise sometimes looks like alpha
    source = FakeSource(times, samples)
    source.name = "MuseX"
    arm = FakeArm(source)
    run_drive(source, FakeCamera(source, resting), TwoKeyGate(_armed(), Condition.CLENCH),
              AlphaDecoder(0.35), build_detector(load_config(CONFIG)), HandSteering(**SETTINGS),
              arm, 20, EventLog(None, log=lambda _: None))
    assert not arm.log


def test_a_clench_does_not_start_hand_steering():
    assert drive([(0, None)], clench=(9.0,))[0]["drives"] == 0


@pytest.mark.parametrize("last, clench, latest, reason", [
    ((14, -1.5, 0, FIST), (), 14.4, "nắm tay"),
    ((14, None), (), 14.7, "không thấy bàn tay"),
    ((14, -1.5, 0, OPEN), (14.0,), 14.6, "nghiến răng")])
def test_fist_no_hand_and_clench_stop_the_arm(last, clench, latest, reason):
    _, arm, text = drive(START + [(11.5, -1.5, 0, OPEN), last], clench=clench)
    assert arm.steps and 14 < arm.stops[0] < latest
    assert all(t < arm.stops[0] for t, *_ in arm.steps)
    assert reason in text


def test_the_time_limit_and_a_lost_headband_stop_the_arm():
    poses = START + [(11, -1.5, 0, OPEN)]
    _, arm, text = drive(poses, max_drive_s=4.0)
    assert arm.steps and arm.stops[0] < 15 and "hết thời gian một lượt" in text

    def lose(samples):
        samples[:, 13 * FS:13 * FS + 40] = np.nan
    _, arm, _ = drive(poses, edit=lose)
    assert 13 < arm.stops[0] < 14.3 and arm.steps[-1][0] < arm.stops[0]


def test_a_dead_camera_stops_the_arm():
    times, samples = make_stream(20, alpha=[(6, 8)])
    source = FakeSource(times, samples)
    source.name = "MuseX"
    arm = FakeArm(source)
    with pytest.raises(RuntimeError, match="camera"):
        run_drive(source, FakeCamera(source, START + [(11, -1.5, 0, OPEN)], dies_at=13),
                  TwoKeyGate(_armed(), Condition.CLENCH, 5.0), AlphaDecoder(0.35),
                  build_detector(load_config(CONFIG)), HandSteering(**SETTINGS), arm, 20,
                  EventLog(None, log=lambda _: None))
    assert arm.steps and arm.log[-1][1] == "stop"


def test_a_half_open_hand_moves_nothing():
    assert not drive(START + [(12, -1.5, 0, 2)])[1].steps


def test_fingers_are_counted_from_the_points():
    points = np.zeros((21, 2))
    for finger, base in enumerate((5, 9, 13, 17)):
        for k in range(4):
            points[base + k] = (finger * 20, -(100 + 25 * k))
    assert hand_row(points)[3] == 4
    for base in (5, 9, 13, 17):
        points[base + 3] = points[base] * 0.7  # curled into the palm
    assert hand_row(points)[3] == 0


def test_another_hand_is_not_taken_over():
    mine, other = (100.0, 100.0, 50.0, 4), (600.0, 100.0, 90.0, 4)
    assert pick_hand([mine, other], None) == other  # nobody followed yet: the nearest hand
    assert pick_hand([other, mine], mine) == mine
    assert pick_hand([other], mine) is None and pick_hand([], mine) is None


def test_a_wrong_model_file_is_refused(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(b"nope"))
    with pytest.raises(RuntimeError, match="not the expected file"):
        ensure_model(tmp_path / "m.task")
    assert not (tmp_path / "m.task").exists()


def test_practice_by_hand_contacts_no_arm(capsys, monkeypatch):
    monkeypatch.setattr("muse_mycobot.cli.ArmApiLink", lambda *a, **k: 1 / 0)
    args = build_parser().parse_args(["drive", "--by", "hand", "--config", CONFIG,
                                      "--threshold", "0.35", "--seconds", "18", "--no-log"])
    times, samples = make_stream(18, alpha=[(6, 8)])
    source = FakeSource(times, samples)
    source.name = "MuseX"
    camera = FakeCamera(source, START + [(12, 1.5, 0, OPEN), (15, 0, -1.5, OPEN)])
    assert run_head_drive(args, source=source, imu=camera) == 0
    out = capsys.readouterr().out
    assert "bàn tay PHẢI" in out and "bàn tay XUỐNG" in out and "[TẬP, không gửi]" in out
    assert HandSource(0).preview


@pytest.mark.parametrize("arm", [False, True])
def test_no_eeg_needs_only_the_camera(capsys, monkeypatch, arm):
    import time
    began = time.monotonic()

    class Clock:  # 20x speed
        def __call__(self):
            return T0 + 20 * (time.monotonic() - began)

    from muse_mycobot import cli, drive as drive_module
    clock = Clock()
    source = type("Source", (drive_module.NoEEG,), {
        "clock": clock, "read": lambda self, timeout_s: time.sleep(0.001)})()
    monkeypatch.setattr(cli, "NoEEG", lambda: source)
    monkeypatch.setattr(cli, "HandOnlyKey", lambda: drive_module.HandOnlyKey(clock))
    robot = FakeArm(source)
    monkeypatch.setattr(cli, "ArmApiLink", lambda *a, **k: robot)
    args = build_parser().parse_args(["drive", "--by", "hand", "--no-eeg", "--config", CONFIG,
                                      "--seconds", "20", "--no-log"] + ["--arm"] * arm)
    camera = FakeCamera(source, [  # a 0.6 s wave first: too short to start anything
        (0, None), (1, 0, 0, OPEN), (1.6, None), (3, 0, 0, OPEN), (7, 1.5, 0, OPEN),
        (10, 1.5, 0, FIST), (11, 0, 0, OPEN), (15, 0, -1.5, OPEN)])
    assert run_head_drive(args, imu=camera) == 0
    out = capsys.readouterr().out
    assert "bàn tay PHẢI" in out and "nắm tay" in out and "bàn tay XUỐNG" in out
    assert "drives=2" in out
    assert {j for _, j, _ in robot.steps} == ({1, 2} if arm else set())
    if arm:
        assert all(not 10.6 < t < 14.9 for t, *_ in robot.steps)  # the fist stopped it


@pytest.mark.parametrize("extra", [["--no-eeg"], ["--no-eeg", "--arm"], [], ["--arm"]])
def test_head_steering_still_needs_the_headband(extra):
    args = build_parser().parse_args(["drive", "--config", CONFIG, *extra])
    with pytest.raises(ValueError):
        run_head_drive(args)


def combo(poses, blinks=(), clench=(), seconds=24, arm=True):
    """Through the real command: eyes closed 6-8 s, then gestures and/or the hand."""
    args = build_parser().parse_args(["drive", "--by", "hand", "--combo", "--config", CONFIG,
                                      "--threshold", "0.35", "--no-log", "--seconds",
                                      str(seconds)] + ["--arm"] * arm)
    times, samples = make_stream(seconds, alpha=[(6, 8)], clench=clench)
    for at in blinks:
        dip = -120 * np.exp(-((times - T0 - at) / 0.06) ** 2)
        samples[0] += dip
        samples[3] += dip
    source = FakeSource(times, samples)
    source.name = "MuseX"
    robot = FakeArm(source)
    assert run_head_drive(args, source=source, imu=FakeCamera(source, poses), link=robot) == 0
    return robot


@pytest.mark.parametrize("blinks, clench, command", [
    ((), (9.0,), "demo"), ((), (9.0, 9.8), "stand"), ((9.0, 9.3, 9.6), (), "grip")])
def test_after_the_beep_a_combo_runs_its_command(blinks, clench, command):
    robot = combo([(0, None)], blinks, clench)
    assert robot.commands == [command] and not robot.steps and not robot.stops


def test_a_raised_hand_steers_and_its_stray_gestures_run_nothing():
    poses = START + [(12, -1.5, 0, OPEN), (15, 0, 0, FIST)]
    robot = combo(poses, blinks=(8.7, 8.95, 9.2), clench=())
    assert robot.steps and not robot.commands


def test_an_unknown_combo_leaves_time_for_the_hand():
    poses = [(0, None), (10.9, 0, 0, OPEN), (13, -1.5, 0, OPEN)]
    robot = combo(poses, blinks=(8.8, 9.1))  # a natural pair: B2 has no command
    assert robot.steps and not robot.commands


@pytest.mark.parametrize("poses, clench, reason", [
    ([(0, None)], (9.0, 12.0), "nghiến răng"),
    ([(0, None), (11.5, 0, 0, FIST)], (9.0,), "nắm tay")])
def test_a_clench_or_a_fist_stops_a_running_combo(poses, clench, reason, capsys):
    robot = combo(poses, clench=clench)
    assert robot.commands == ["demo"] and len(robot.stops) == 1
    assert reason in capsys.readouterr().out


def test_combo_practice_sends_nothing(capsys):
    robot = combo([(0, None)], clench=(9.0,), arm=False)
    out = capsys.readouterr().out
    assert not robot.log and "[TẬP, không gửi] combo C: chạy demo" in out and "Combo xong" in out


@pytest.mark.parametrize("extra", [["--by", "hand", "--no-eeg"], ["--threshold", "0.4"]])
def test_combos_need_the_headband_and_the_hand_mode(extra):
    args = build_parser().parse_args(["drive", "--combo", "--config", CONFIG, *extra])
    with pytest.raises(ValueError, match="--combo"):
        run_head_drive(args)
