"""Run named pose sequences on the myCobot 280 Pi, on command over TCP.

Runs on the Pi with Python 3.8 or later; the real arm also needs pymycobot.
The message format is described in README.md in this folder.
"""

import argparse
import inspect
import json
import math
import os
import re
import select
import signal
import socket
import subprocess
import time
from pathlib import Path

N_JOINTS = 6
MAX_LINE_BYTES = 4096
MAX_READ_FAILURES = 3  # failed angle reads in a row while moving before giving up
STOP_ATTEMPTS = 3


class ArmError(Exception):
    """The serial link to the arm failed."""


def port_holders(port):
    """Return (pid, command) for each other process that has the serial port open.

    Best effort, using fuser: without root it only sees this user's processes,
    so it also tries ``sudo -n``, which never asks for a password.
    """
    path = os.path.realpath(port)
    for command in (["fuser", path], ["sudo", "-n", "fuser", path]):
        try:
            found = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   universal_newlines=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        pids = sorted({int(p) for p in re.findall(r"\d+", found)} - {os.getpid()})
        if pids:
            holders = []
            for pid in pids:
                try:
                    with open("/proc/{}/cmdline".format(pid), "rb") as stream:
                        cmdline = stream.read().replace(b"\0", b" ").decode("utf-8", "replace")
                except OSError:
                    cmdline = "?"
                holders.append((pid, cmdline.strip()))
            return holders
    return []


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))

    def angles(name, values):
        if not isinstance(values, list) or len(values) != N_JOINTS or not all(
                is_number(v) for v in values):
            raise ValueError("{} needs {} numbers".format(name, N_JOINTS))

    angles("joint_min_deg", config["joint_min_deg"])
    angles("joint_max_deg", config["joint_max_deg"])
    for name in ("max_step_deg", "reach_tolerance_deg", "step_timeout_s", "link_timeout_s"):
        if not is_number(config[name]) or config[name] <= 0:
            raise ValueError("{} must be positive".format(name))
    if not (type(config["speed"]) is int and 1 <= config["speed"] <= config["max_speed"] <= 100):
        raise ValueError("speed must be a whole number from 1 to max_speed, at most 100")
    for name, pose in config["poses"].items():
        angles("pose " + name, pose)
        for joint, (a, low, high) in enumerate(
                zip(pose, config["joint_min_deg"], config["joint_max_deg"]), start=1):
            if not low <= a <= high:
                raise ValueError("pose {}: joint {} is outside its limits".format(name, joint))
    for name, steps in config["sequences"].items():
        if name in ("stop", "ping"):
            raise ValueError("{} is a built-in command".format(name))
        if not isinstance(steps, list) or not steps:
            raise ValueError("sequence {} needs a list of poses".format(name))
        unknown = [s for s in steps if s not in config["poses"]]
        if unknown:
            raise ValueError("sequence {}: unknown poses {}".format(name, unknown))
    return config


class DryRunArm:
    """Pretends to move at 60 degrees per second."""

    def __init__(self, clock=time.monotonic, log=print):
        self.clock = clock
        self.log = log
        self._from = [0.0] * N_JOINTS
        self._to = list(self._from)
        self._start = self._arrive = 0.0

    def angles(self):
        if self.clock() >= self._arrive:
            return list(self._to)
        share = (self.clock() - self._start) / (self._arrive - self._start)
        return [a + (b - a) * share for a, b in zip(self._from, self._to)]

    def move(self, target, speed):
        self.log("[dry-run] move to {} at speed {}".format(target, speed))
        self._from = self.angles()
        self._to = list(target)
        self._start = self.clock()
        self._arrive = self._start + max(abs(a - b) for a, b in zip(self._from, self._to)) / 60

    def stop(self):
        self.log("[dry-run] stop")
        self._to = self.angles()
        self._from = list(self._to)
        self._arrive = self.clock()


class MyCobotArm:
    def __init__(self, port, baudrate):
        try:
            from pymycobot import MyCobot280 as Driver
        except ImportError:  # older pymycobot releases
            from pymycobot.mycobot import MyCobot as Driver
        self._arm = Driver(port, baudrate)
        # Newer pymycobot can wait for the motion to finish unless _async is
        # set, which would hold up a stop command.
        parameters = inspect.signature(self._arm.send_angles).parameters
        self._options = {"_async": True} if "_async" in parameters else {}
        time.sleep(0.5)

    def _call(self, name, *args, **options):
        try:
            return getattr(self._arm, name)(*args, **options)
        except Exception as exc:  # pyserial and pymycobot raise many kinds
            raise ArmError("{} failed: {}".format(name, exc))

    def angles(self):
        values = self._call("get_angles")
        if not isinstance(values, list) or len(values) != N_JOINTS:
            return None  # the driver returns -1 or [] when a read fails
        return [float(v) for v in values]

    def move(self, target, speed):
        self._call("send_angles", list(target), speed, **self._options)

    def stop(self):
        self._call("stop")


def reply(seq, status, reason):
    return {"seq": seq, "status": status, "reason": reason}


class SequenceRunner:
    """Move through a sequence one pose at a time, checking each step first.

    A serial error never crashes the server: the runner stops the arm, retrying
    the stop a few times, and then refuses all motion until the server is
    restarted (``fault``).
    """

    def __init__(self, arm, config, clock=time.monotonic, log=print, retry_wait_s=0.1):
        self.arm = arm
        self.config = config
        self.clock = clock
        self.log = log
        self.retry_wait_s = retry_wait_s
        self.seq = None  # command being run
        self.fault = None  # why motion is refused until a restart
        self._steps = []
        self._target = None
        self._deadline = 0.0
        self._read_failures = 0

    @property
    def busy(self):
        return self.seq is not None

    def start(self, seq, name):
        if self.fault:
            return reply(seq, "rejected", "arm_fault")
        self.seq = seq
        self._steps = list(self.config["sequences"][name])
        return self._next_step()

    def _read(self):
        try:
            angles = self.arm.angles()
        except ArmError as exc:
            self.log("arm read failed: {}".format(exc))
            angles = None
        self._read_failures = 0 if angles is not None else self._read_failures + 1
        return angles

    def _next_step(self):
        if not self._steps:
            seq, self.seq = self.seq, None
            return reply(seq, "done", "ok")
        current = self._read()
        if current is None:
            return self.stop("cannot_read_angles", "rejected")
        target = [float(a) for a in self.config["poses"][self._steps.pop(0)]]
        if max(abs(t - c) for t, c in zip(target, current)) > self.config["max_step_deg"]:
            return self.stop("step_too_large", "rejected")
        self._target = target
        self._deadline = self.clock() + self.config["step_timeout_s"]
        try:
            self.arm.move(target, self.config["speed"])
        except ArmError as exc:
            return self._fail(str(exc))
        return None

    def update(self):
        if not self.busy:
            return None
        current = self._read()
        if self._read_failures >= MAX_READ_FAILURES:
            return self._fail("arm stopped answering")
        tolerance = self.config["reach_tolerance_deg"]
        if current is not None and all(abs(c - t) <= tolerance
                                       for c, t in zip(current, self._target)):
            return self._next_step()
        if self.clock() >= self._deadline:
            return self.stop("step_timeout")
        return None

    def _fail(self, why):
        self.fault = why
        self.log("ARM FAULT: {}. Motion is refused until the server restarts.".format(why))
        return self.stop("arm_error")

    def _halt(self):
        for attempt in range(1, STOP_ATTEMPTS + 1):
            try:
                self.arm.stop()
                return True
            except ArmError as exc:
                self.log("stop attempt {} failed: {}".format(attempt, exc))
                time.sleep(self.retry_wait_s)
        self.fault = "stop_failed"
        self.log("COULD NOT STOP THE ARM: cut its power now.")
        return False

    def stop(self, reason, status="stopped"):
        """Stop the arm whether or not a sequence runs; report the one that ran.

        Also reports, with no sequence number, a stop that failed.
        """
        seq, self.seq = self.seq, None
        self._steps = []
        if not self._halt():
            return reply(seq, "stop_failed", "cut_the_power")
        return reply(seq, status, reason) if seq is not None else None


class Server:
    """One sender at a time. Losing it, or hearing nothing for a while, stops the arm."""

    def __init__(self, runner, host, port, poll_s=0.1, log=print):
        self.runner = runner
        self.poll_s = poll_s
        self.log = log
        self.link_timeout_s = runner.config["link_timeout_s"]
        self.client = None
        self.last_seq = None
        self._buffer = b""
        self._heard = 0.0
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
            self.runner.stop("server_closed")
        finally:
            if self.client is not None:
                self.client.close()
                self.client = None
            self.listener.close()

    def step(self):
        sockets = [self.listener] + ([self.client] if self.client else [])
        ready = select.select(sockets, [], [], self.poll_s)[0]
        if self.client is not None and self.client in ready:
            self._receive()
        if self.listener in ready:
            self._accept()
        self._send(self.runner.update())
        if self.client is not None and time.monotonic() - self._heard > self.link_timeout_s:
            self._drop("nothing heard for {:g}s".format(self.link_timeout_s))

    def _accept(self):
        connection, address = self.listener.accept()
        if self.client is not None:
            self.log("refused {}: another sender is connected".format(address[0]))
            connection.close()
            return
        connection.settimeout(1.0)
        self.client = connection
        self.last_seq = None
        self._buffer = b""
        self._heard = time.monotonic()
        self.log("connected: {}".format(address[0]))

    def _drop(self, why):
        self.log("disconnected ({}): stopping the arm".format(why))
        self.client.close()
        self.client = None
        self.runner.stop("link_lost")

    def _receive(self):
        try:
            data = self.client.recv(MAX_LINE_BYTES)
        except OSError as exc:
            self._drop(str(exc))
            return
        if not data:
            self._drop("closed by sender")
            return
        self._heard = time.monotonic()
        lines = (self._buffer + data).split(b"\n")
        self._buffer = lines.pop()
        for line in lines:
            if self.client is None:
                return
            if line.strip():
                self._send(self.handle(line), line)
        if self.client is not None and len(self._buffer) > MAX_LINE_BYTES:
            self._drop("message too long")

    def handle(self, line):
        try:
            message = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            return reply(None, "rejected", "invalid_json")
        if not isinstance(message, dict):
            return reply(None, "rejected", "invalid_message")
        command, seq = message.get("command"), message.get("seq")
        if command == "ping":
            return None
        if command == "stop":  # always honoured, whatever else the message holds
            return self.runner.stop("stop_command") or reply(seq, "stopped", "stop_command")
        if type(seq) is not int:
            return reply(None, "rejected", "invalid_seq")
        if self.last_seq is not None and seq <= self.last_seq:
            return reply(seq, "rejected", "old_or_duplicate_seq")
        self.last_seq = seq
        if not isinstance(command, str) or command not in self.runner.config["sequences"]:
            return reply(seq, "rejected", "unknown_command")
        if self.runner.fault:
            return reply(seq, "rejected", "arm_fault")
        if self.runner.busy:
            return reply(seq, "rejected", "busy")
        self.log("running {} (seq {})".format(command, seq))
        return self.runner.start(seq, command) or reply(seq, "started", "ok")

    def _send(self, message, received=None):
        if message is None:
            return
        text = json.dumps(message)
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
                        help="address to listen on: the Pi's Tailscale IP for remote senders")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", default=str(Path(__file__).with_name("arm_config.json")))
    parser.add_argument("--allow-shared-port", action="store_true",
                        help="start even if another program has the serial port open")
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    # A closed SSH window or `kill` must stop the arm as Ctrl+C does.
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)

    def log(text):
        print(text, flush=True)

    config = load_config(args.config)
    if args.robot == "mycobot":
        holders = port_holders(config["port"])
        if holders and not args.allow_shared_port:
            raise SystemExit(
                "{} is already open in:\n{}\nTwo programs on one serial port garble each "
                "other's replies. Stop that program first, or pass --allow-shared-port.".format(
                    config["port"],
                    "\n".join("  pid {}: {}".format(pid, cmd) for pid, cmd in holders)))
        arm = MyCobotArm(config["port"], config["baudrate"])
        try:
            angles = arm.angles()
        except ArmError as exc:
            raise SystemExit("cannot talk to the arm: {}".format(exc))
        if angles is None:
            raise SystemExit("cannot read the arm's angles: check port and baudrate")
        log("current angles: {}".format(angles))
    else:
        arm = DryRunArm(log=log)
    server = Server(SequenceRunner(arm, config, log=log), args.host, args.port, log=log)
    log("{} arm, listening on {}:{}, sequences: {}. Ctrl+C to stop".format(
        args.robot, server.address[0], server.address[1], ", ".join(config["sequences"])))
    try:
        server.run()
    except KeyboardInterrupt:
        log("stopped")


if __name__ == "__main__":
    main()
