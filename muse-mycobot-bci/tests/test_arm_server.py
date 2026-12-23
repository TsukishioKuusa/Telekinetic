import ast
import importlib.util
import json
import socket
import threading
import time
from pathlib import Path

import pytest

from muse_mycobot.control.robot_link import PiLink

PI = Path(__file__).parents[1] / "pi"
spec = importlib.util.spec_from_file_location("arm_server", PI / "arm_server.py")
arm_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm_server)


class FakeArm:
    """Reaches every target at once unless ``stuck``; can fail to read."""

    def __init__(self):
        self.position = [0.0] * 6
        self.moves = []
        self.stops = 0
        self.stuck = False
        self.readable = True

    def angles(self):
        return list(self.position) if self.readable else None

    def move(self, target, speed):
        self.moves.append(target)
        if not self.stuck:
            self.position = list(target)

    def stop(self):
        self.stops += 1


@pytest.fixture
def config():
    return arm_server.load_config(PI / "arm_config.json")


def drive(runner, limit=50):
    replies = []
    for _ in range(limit):
        message = runner.update()
        if message:
            replies.append(message)
        if not runner.busy:
            break
    return replies


def test_sequence_runs_every_pose_in_order(config):
    arm = FakeArm()
    runner = arm_server.SequenceRunner(arm, config)
    assert runner.start(1, "demo") is None
    assert drive(runner) == [{"seq": 1, "status": "done", "reason": "ok"}]
    poses = config["poses"]
    assert arm.moves == [poses[name] for name in config["sequences"]["demo"]]


def test_unsafe_starts_and_stuck_steps_stop_the_arm(config):
    arm = FakeArm()
    arm.position = [80.0, 0, 0, 0, 0, 0]
    runner = arm_server.SequenceRunner(arm, config)
    assert runner.start(1, "demo")["reason"] == "step_too_large" and arm.moves == []
    arm.readable = False
    assert runner.start(2, "demo")["reason"] == "cannot_read_angles"

    clock = [0.0]
    arm, runner = FakeArm(), None
    arm.stuck = True
    runner = arm_server.SequenceRunner(arm, config, clock=lambda: clock[0])
    runner.start(3, "demo")
    clock[0] = 9
    assert runner.update() == {"seq": 3, "status": "stopped", "reason": "step_timeout"}
    assert arm.stops == 1 and not runner.busy


def server(config, arm, **options):
    instance = arm_server.Server(arm_server.SequenceRunner(arm, config), "127.0.0.1", 0,
                                 poll_s=0.01, log=lambda _: None, **options)
    finished = threading.Event()

    def loop():
        while not finished.is_set():
            instance.step()

    thread = threading.Thread(target=loop)
    thread.start()

    def close():
        finished.set()
        thread.join(2)
        instance.close()

    return instance, close


@pytest.mark.parametrize("line, reason", [
    (b"demo", "invalid_json"),
    (b"[1]", "invalid_message"),
    (b'{"command": "demo"}', "invalid_seq"),
    (b'{"seq": true, "command": "demo"}', "invalid_seq"),
    (b'{"seq": 1, "command": "dance"}', "unknown_command"),
])
def test_bad_messages_never_move_the_arm(config, line, reason):
    arm = FakeArm()
    instance = arm_server.Server(arm_server.SequenceRunner(arm, config), "127.0.0.1", 0,
                                 log=lambda _: None)
    try:
        assert instance.handle(line)["reason"] == reason
    finally:
        instance.close()
    assert arm.moves == []


def test_busy_duplicate_and_stop(config):
    arm = FakeArm()
    arm.stuck = True
    instance = arm_server.Server(arm_server.SequenceRunner(arm, config), "127.0.0.1", 0,
                                 log=lambda _: None)
    try:
        assert instance.handle(b'{"seq": 1, "command": "demo"}')["status"] == "started"
        assert instance.handle(b'{"seq": 2, "command": "demo"}')["reason"] == "busy"
        assert instance.handle(b'{"seq": 2, "command": "demo"}')["reason"] == "old_or_duplicate_seq"
        assert instance.handle(b'{"command": "stop"}') == {
            "seq": 1, "status": "stopped", "reason": "stop_command"}
    finally:
        instance.close()


@pytest.mark.parametrize("how", ["close", "silence"])
def test_losing_the_sender_stops_the_arm(config, how):
    arm = FakeArm()
    arm.stuck = True
    config["link_timeout_s"] = 0.3 if how == "silence" else 30
    instance, close = server(config, arm)
    try:
        with socket.create_connection(instance.address, timeout=2) as sender:
            sender.sendall(b'{"seq": 1, "command": ')  # split across two writes
            sender.sendall(b'"demo"}\n')
            assert json.loads(sender.makefile().readline())["status"] == "started"
            if how == "silence":
                deadline = time.monotonic() + 2
                while arm.stops == 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert arm.stops >= 1
        deadline = time.monotonic() + 2
        while arm.stops == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert arm.stops >= 1
    finally:
        close()


def test_laptop_link_runs_a_sequence_on_the_server(config):
    arm = FakeArm()
    config["link_timeout_s"] = 0.5  # pings every 0.1 s keep it alive
    instance, close = server(config, arm)
    try:
        link = PiLink(*instance.address, ping_s=0.1)
        assert link.send("demo")
        replies, deadline = [], time.monotonic() + 3
        while not any(r["status"] == "done" for r in replies) and time.monotonic() < deadline:
            replies += link.replies()
            time.sleep(0.02)
        assert [r["status"] for r in replies] == ["started", "done"]
        time.sleep(0.8)  # longer than link_timeout_s: pings must keep it connected
        assert link.alive and link.send("demo")
        link.close()
        deadline = time.monotonic() + 2
        while instance.client is not None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert instance.client is None
    finally:
        close()


def test_config_mistakes_are_caught(tmp_path, config):
    config["sequences"]["bad"] = ["home", "jump"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="unknown poses"):
        arm_server.load_config(path)


def test_server_parses_on_the_pi_python():
    ast.parse((PI / "arm_server.py").read_text(encoding="utf-8"), feature_version=(3, 8))
