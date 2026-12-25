"""The arm server of the Raspberry Pi with a fake robot, over a real socket."""
import importlib.util
import json
import socket
import threading
import time

import pytest

from telekinetic import ROOT, load_config
from telekinetic.arm import RemoteArm

spec = importlib.util.spec_from_file_location("arm_server", ROOT / "pi" / "arm_server.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
TOKEN = "test-token-123"


class FakeRobot(server.DryRobot):
    def __init__(self):
        super().__init__()
        self.stops, self.moving, self.moves = 0, 0, []

    def send_angle(self, joint, degree, speed, _async=False):
        self.moves.append((joint, degree, speed))
        super().send_angle(joint, degree, speed)

    def is_moving(self):
        return self.moving

    def stop(self):
        self.stops += 1


@pytest.fixture
def pi():
    robot, port, ready = FakeRobot(), [], threading.Event()
    threading.Thread(target=server.serve, daemon=True, args=(
        server.Arm(robot), TOKEN, "127.0.0.1", 0, lambda p: (port.append(p), ready.set()))).start()
    assert ready.wait(5)
    return robot, port[0]


class Raw:
    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.lines = self.sock.makefile("r")

    def ask(self, **message):
        self.sock.sendall((json.dumps(message) + "\n").encode())
        return json.loads(self.lines.readline())


def until(condition, seconds=5):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.02)
    assert condition()


def test_every_configured_action_exists_on_the_pi():
    assert set(load_config()["tasks"].values()) <= set(server.ACTIONS)


def test_laptop_client_moves_the_arm_and_leaving_stops_it(pi):
    robot, port = pi
    results = []
    arm = RemoteArm(dict(left="TURN_LEFT", bad="FLY"), "127.0.0.1", TOKEN, port, lambda *r: results.append(r))
    arm.act("left")
    until(lambda: results)
    arm.act("bad")
    until(lambda: len(results) == 2)
    assert results == [("TURN_LEFT", "ok"), ("FLY", "unknown_action")]
    assert robot.moves == [(1, 10.0, server.SPEED)]
    arm.close()
    until(lambda: robot.stops)


def test_wrong_token_is_refused(pi):
    robot, port = pi
    with pytest.raises(RuntimeError):
        RemoteArm({}, "127.0.0.1", "wrong-token", port)
    assert Raw(port).ask(op="act", action="TURN_LEFT")["status"] == "denied"
    assert not robot.moves


def test_a_request_must_be_fresh_and_works_once(pi):
    robot, port = pi
    laptop = Raw(port)
    laptop.ask(op="hello", token=TOKEN)
    assert laptop.ask(op="act", action="TURN_LEFT")["status"] == "stale"
    nonce = laptop.ask(op="ping")["nonce"]
    assert laptop.ask(op="act", action="TURN_LEFT", nonce=nonce)["status"] == "ok"
    assert laptop.ask(op="act", action="TURN_LEFT", nonce=nonce)["status"] == "stale"
    nonce = laptop.ask(op="ping")["nonce"]
    time.sleep(server.NONCE_LIFE + 0.1)
    assert laptop.ask(op="act", action="TURN_LEFT", nonce=nonce)["status"] == "stale"
    assert len(robot.moves) == 1


def test_silent_laptop_stops_the_arm(pi):
    robot, port = pi
    laptop = Raw(port)
    laptop.ask(op="hello", token=TOKEN)
    until(lambda: robot.stops, server.LINK_TIMEOUT + 2)
    assert laptop.lines.readline() == ""


def test_limits_and_busy():
    robot = FakeRobot()
    arm = server.Arm(robot)
    assert [arm.act("TURN_LEFT") for _ in range(4)] == ["ok", "ok", "ok", "limit"]
    assert arm.act("TURN_RIGHT") == "ok"
    robot.moving = 1
    assert arm.act("TURN_RIGHT") == "busy"
    robot.moving = -1  # no valid answer from the robot
    assert arm.act("TURN_RIGHT") == "busy"
