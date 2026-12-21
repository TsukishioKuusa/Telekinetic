import ast
import importlib.util
import json
import socket
import threading
from pathlib import Path

import pytest

PI = Path(__file__).parents[1] / "pi"
spec = importlib.util.spec_from_file_location("arm_server", PI / "arm_server.py")
arm_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm_server)


class FakeArm:
    def __init__(self):
        self.position = [0.0] * 6
        self.moves = []
        self.stops = 0
        self.stopped = threading.Event()

    def angles(self):
        return self.position and list(self.position)

    def move(self, target, speed):
        self.moves.append(target)

    def stop(self):
        self.stops += 1
        self.stopped.set()


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def config():
    return arm_server.load_config(PI / "arm_config.json")


@pytest.fixture
def setup(config):
    arm, clock = FakeArm(), Clock()
    return arm, clock, arm_server.Controller(arm, config, clock)


def send(controller, seq=1, command="left", confidence=0.9):
    message = {"seq": seq, "command": command, "confidence": confidence}
    return controller.handle(json.dumps(message).encode())


def test_command_moves_then_reports_done(setup):
    arm, _, controller = setup
    assert send(controller)["status"] == "started"
    assert arm.moves == [[25, 0, 0, 0, 0, 0]]
    assert controller.update() is None
    assert send(controller, 2)["reason"] == "busy"
    arm.position = [24, -1, 0, 0, 0, 0]
    assert controller.update() == {"seq": 1, "status": "done", "reason": "ok"}
    # The next relative move builds on the target, not on the sagging position.
    send(controller, 3)
    assert arm.moves[-1] == [50, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("line, reason", [
    (b"left", "invalid_json"),
    (b"\xff", "invalid_json"),
    (b"[1]", "invalid_message"),
    (b'{"command": "left", "confidence": 1}', "invalid_seq"),
    (b'{"seq": true, "command": "left", "confidence": 1}', "invalid_seq"),
    (b'{"seq": 1, "command": "dance", "confidence": 1}', "unknown_command"),
    (b'{"seq": 1, "command": ["left"], "confidence": 1}', "unknown_command"),
    (b'{"seq": 1, "command": "left"}', "invalid_confidence"),
    (b'{"seq": 1, "command": "left", "confidence": NaN}', "invalid_confidence"),
    (b'{"seq": 1, "command": "left", "confidence": 0.5}', "low_confidence"),
])
def test_bad_messages_never_move_the_arm(setup, line, reason):
    arm, _, controller = setup
    assert controller.handle(line)["reason"] == reason
    assert arm.moves == []


def test_duplicate_limits_and_failed_reads_are_rejected(setup):
    arm, _, controller = setup
    send(controller, 5, "dance")
    assert send(controller, 5)["reason"] == "old_or_duplicate_seq"
    arm.position = [80.0, 0, 0, 0, 0, 0]
    assert send(controller, 6)["reason"] == "joint1_limit"
    arm.position = [120.0, 0, 0, 0, 0, 0]
    assert send(controller, 7, "home")["reason"] == "travel_too_large"
    arm.position = None
    assert send(controller, 8)["reason"] == "cannot_read_angles"
    assert arm.moves == []


def test_stop_and_timeout_stop_the_arm(setup):
    arm, clock, controller = setup
    send(controller)
    assert controller.handle(b'{"command": "stop"}')["status"] == "stopped"
    assert arm.stops == 1 and controller.moving is None
    send(controller, 2)
    clock.now = 11
    assert controller.update()["reason"] == "motion_timeout"
    assert arm.stops == 2


@pytest.mark.parametrize("how", ["close", "silence"])
def test_losing_the_sender_stops_a_moving_arm(config, how):
    arm = FakeArm()
    config["link_timeout_s"] = 0.3 if how == "silence" else 30
    server = arm_server.Server(arm_server.Controller(arm, config), "127.0.0.1", 0,
                               poll_s=0.02, log=lambda _: None)
    finished = threading.Event()

    def loop():
        while not finished.is_set():
            server.step()

    thread = threading.Thread(target=loop)
    thread.start()
    try:
        with socket.create_connection(server.address, timeout=2) as sender:
            # One message split over two writes still counts as one line.
            sender.sendall(b'{"seq": 1, "command": "left", ')
            sender.sendall(b'"confidence": 1}\n')
            assert json.loads(sender.makefile().readline())["status"] == "started"
            assert not arm.stopped.is_set()
            if how == "silence":
                assert arm.stopped.wait(2)
        assert arm.stopped.wait(2)
    finally:
        finished.set()
        thread.join(2)
        server.close()


def test_config_mistakes_are_caught(tmp_path, config):
    config["commands"]["up"] = {"move_by": [1, 2]}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="up needs 6 numbers"):
        arm_server.load_config(path)


@pytest.mark.parametrize("name", ["arm_server.py", "send_commands.py"])
def test_scripts_parse_on_the_pi_python(name):
    ast.parse((PI / name).read_text(encoding="utf-8"), feature_version=(3, 8))
