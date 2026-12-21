"""Receive commands over TCP and move the myCobot 280 Pi. Runs on the Pi.

Standalone on purpose: needs only Python 3.8 and, for the real arm, pymycobot.
The protocol and setup are described in README.md next to this file.
"""

import argparse
import inspect
import json
import math
import select
import signal
import socket
import time
from pathlib import Path

N_JOINTS = 6
MAX_LINE_BYTES = 4096


def is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))

    def joints(name, values):
        if not isinstance(values, list) or len(values) != N_JOINTS or not all(
            is_number(v) for v in values
        ):
            raise ValueError("{} needs {} numbers".format(name, N_JOINTS))

    joints("joint_min_deg", config["joint_min_deg"])
    joints("joint_max_deg", config["joint_max_deg"])
    for name in ("max_travel_deg", "reach_tolerance_deg", "motion_timeout_s", "link_timeout_s"):
        if not is_number(config[name]) or config[name] <= 0:
            raise ValueError("{} must be positive".format(name))
    if not is_number(config["min_confidence"]) or not 0 <= config["min_confidence"] <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    if type(config["speed"]) is not int or not 1 <= config["speed"] <= 100:
        raise ValueError("speed must be a whole number from 1 to 100")
    for name, action in config["commands"].items():
        if name in ("stop", "ping"):
            raise ValueError("{} is built in and cannot be redefined".format(name))
        if len(action) != 1 or not set(action) <= {"move_by", "move_to"}:
            raise ValueError("{} needs either move_by or move_to".format(name))
        joints(name, next(iter(action.values())))
    return config


class DryRunArm:
    """Pretends to move: reaches each target after one second."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._angles = [0.0] * N_JOINTS
        self._target = self._angles
        self._arrival = 0.0

    def angles(self):
        if self.clock() >= self._arrival:
            self._angles = self._target
        return list(self._angles)

    def move(self, target, speed):
        print("[dry-run] move to {} at speed {}".format(target, speed), flush=True)
        self._target = list(target)
        self._arrival = self.clock() + 1.0

    def stop(self):
        print("[dry-run] stop", flush=True)
        self._target = self._angles


class MyCobotArm:
    def __init__(self, port, baudrate):
        try:
            from pymycobot import MyCobot280 as Driver
        except ImportError:  # older pymycobot releases only have MyCobot
            from pymycobot.mycobot import MyCobot as Driver
        self._arm = Driver(port, baudrate)
        # Without _async, newer releases may wait for the arm before returning,
        # which would delay a stop command.
        has_async = "_async" in inspect.signature(self._arm.send_angles).parameters
        self._options = {"_async": True} if has_async else {}
        time.sleep(0.5)

    def angles(self):
        """Return six angles, or None when the read failed."""
        values = self._arm.get_angles()
        if not isinstance(values, list) or len(values) != N_JOINTS:
            return None
        return [float(v) for v in values]

    def move(self, target, speed):
        self._arm.send_angles(target, speed, **self._options)

    def stop(self):
        self._arm.stop()


class Controller:
    """Decide what each message does. Never queues: a busy arm ignores commands."""

    def __init__(self, arm, config, clock=time.monotonic):
        self.arm = arm
        self.config = config
        self.clock = clock
        self.last_seq = None
        self.moving = None  # sequence number of the running command
        self._target = None
        self._deadline = 0.0

    def new_session(self):
        self.last_seq = None

    def stop(self):
        """Always tell the arm to stop, even if it should already be still."""
        self.moving = None
        self._target = None
        self.arm.stop()

    def handle(self, line):
        """Process one message; return the reply, or None for a ping."""
        try:
            message = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            return self._reply(None, "rejected", "invalid_json")
        if not isinstance(message, dict):
            return self._reply(None, "rejected", "invalid_message")
        command = message.get("command")
        seq = message.get("seq")
        if command == "ping":
            return None
        if command == "stop":  # works whatever else the message contains
            self.stop()
            return self._reply(seq, "stopped", "stop_command")
        if type(seq) is not int:
            return self._reply(None, "rejected", "invalid_seq")
        if self.last_seq is not None and seq <= self.last_seq:
            return self._reply(seq, "rejected", "old_or_duplicate_seq")
        self.last_seq = seq
        if not isinstance(command, str) or command not in self.config["commands"]:
            return self._reply(seq, "rejected", "unknown_command")
        confidence = message.get("confidence")
        if not is_number(confidence) or not 0 <= confidence <= 1:
            return self._reply(seq, "rejected", "invalid_confidence")
        if confidence < self.config["min_confidence"]:
            return self._reply(seq, "rejected", "low_confidence")
        if self.moving is not None:
            return self._reply(seq, "rejected", "busy")
        return self._start(seq, self.config["commands"][command])

    def _start(self, seq, action):
        current = self.arm.angles()
        if current is None:
            return self._reply(seq, "rejected", "cannot_read_angles")
        if "move_to" in action:
            target = [float(a) for a in action["move_to"]]
        else:
            # Start from the last target where the arm is close to it, so small
            # errors such as sagging do not add up over many commands.
            base = current
            if self._target is not None:
                base = [t if abs(t - c) <= self.config["reach_tolerance_deg"] else c
                        for t, c in zip(self._target, current)]
            target = [round(b + d, 2) for b, d in zip(base, action["move_by"])]
        limits = zip(target, self.config["joint_min_deg"], self.config["joint_max_deg"])
        for joint, (angle, low, high) in enumerate(limits, start=1):
            if not low <= angle <= high:
                return self._reply(seq, "rejected", "joint{}_limit".format(joint))
        if max(abs(t - c) for t, c in zip(target, current)) > self.config["max_travel_deg"]:
            return self._reply(seq, "rejected", "travel_too_large")
        # Recorded first, so a failure inside move() still counts as moving.
        self.moving = seq
        self._target = target
        self._deadline = self.clock() + self.config["motion_timeout_s"]
        self.arm.move(target, self.config["speed"])
        return self._reply(seq, "started", "ok")

    def update(self):
        """Check a running motion; return a reply when it ends."""
        if self.moving is None:
            return None
        seq = self.moving
        current = self.arm.angles()
        if current is not None and all(
            abs(c - t) <= self.config["reach_tolerance_deg"]
            for c, t in zip(current, self._target)
        ):
            self.moving = None
            return self._reply(seq, "done", "ok")
        if self.clock() >= self._deadline:
            self.stop()
            return self._reply(seq, "stopped", "motion_timeout")
        return None

    @staticmethod
    def _reply(seq, status, reason):
        return {"seq": seq, "status": status, "reason": reason}


class Server:
    """One sender at a time; losing it, or 3 s of silence, stops the arm."""

    def __init__(self, controller, host, port, poll_s=0.1, log=print):
        self.controller = controller
        self.poll_s = poll_s
        self.log = log
        self.link_timeout_s = controller.config["link_timeout_s"]
        self.client = None
        self._buffer = b""
        self._last_heard = 0.0
        self.listener = socket.socket()
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((host, port))
        self.listener.listen(2)
        self.address = self.listener.getsockname()

    def run(self):
        try:
            while True:
                self.step()
        finally:
            self.close()

    def close(self):
        try:
            self.controller.stop()
        finally:
            if self.client is not None:
                self.client.close()
                self.client = None
            self.listener.close()

    def step(self):
        sockets = [self.listener] + ([self.client] if self.client else [])
        ready, _, _ = select.select(sockets, [], [], self.poll_s)
        if self.client is not None and self.client in ready:
            self._receive()
        if self.listener in ready:
            self._accept()
        self._send(self.controller.update())
        if self.client and time.monotonic() - self._last_heard > self.link_timeout_s:
            self._drop("no message for {:g}s".format(self.link_timeout_s))

    def _accept(self):
        connection, address = self.listener.accept()
        if self.client is not None:
            self.log("refused {}: another sender is connected".format(address[0]))
            connection.close()
            return
        connection.settimeout(1.0)
        self.client = connection
        self._buffer = b""
        self._last_heard = time.monotonic()
        self.controller.new_session()
        self.log("connected: {}".format(address[0]))

    def _drop(self, reason):
        self.log("disconnected ({}): stopping the arm".format(reason))
        self.client.close()
        self.client = None
        self.controller.stop()

    def _receive(self):
        try:
            data = self.client.recv(MAX_LINE_BYTES)
        except OSError as exc:
            self._drop(str(exc))
            return
        if not data:
            self._drop("closed by sender")
            return
        self._last_heard = time.monotonic()
        lines = (self._buffer + data).split(b"\n")
        self._buffer = lines.pop()
        for line in lines:
            if self.client is None:
                return
            if line.strip():
                self._send(self.controller.handle(line), line)
        if self.client is not None and len(self._buffer) > MAX_LINE_BYTES:
            self._drop("message too long")

    def _send(self, reply, received=None):
        if reply is None:
            return
        text = json.dumps(reply)
        if received is not None:
            self.log("<- {}".format(received[:200].decode("utf-8", "replace").strip()))
        self.log("-> {}".format(text))
        if self.client is not None:
            try:
                self.client.sendall(text.encode("utf-8") + b"\n")
            except OSError as exc:
                self._drop(str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", choices=["dry-run", "mycobot"], default="dry-run")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on; use the Pi's Tailscale IP for remote senders")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", default=str(Path(__file__).with_name("arm_config.json")))
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    # A closed SSH window or `kill` must stop the arm, like Ctrl+C does.
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)

    config = load_config(args.config)
    if args.robot == "mycobot":
        arm = MyCobotArm(config["port"], config["baudrate"])
        angles = arm.angles()
        if angles is None:
            raise SystemExit("cannot read the arm's angles: check port and baudrate")
        print("current angles: {}".format(angles), flush=True)
    else:
        arm = DryRunArm()
    server = Server(Controller(arm, config), args.host, args.port,
                    log=lambda text: print(text, flush=True))
    print("{} arm, listening on {}:{}, Ctrl+C to stop".format(args.robot, *server.address),
          flush=True)
    try:
        server.run()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
