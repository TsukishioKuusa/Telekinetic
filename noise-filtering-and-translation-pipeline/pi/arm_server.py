#!/usr/bin/env python3
"""Runs ON the myCobot 280 Pi. Moves the arm only for named, fresh, authenticated requests.

    python3 arm_server.py --token SECRET                   # dry run: prints, never moves
    python3 arm_server.py --token SECRET --enable-motion   # really moves the arm

Copy this file to the Pi; it only needs pymycobot, which Elephant's system image already has.

Protocol: one JSON object per line over TCP.
  {"op": "hello", "token": ...}            must come first
  {"op": "ping"}                           at least every 2 s, else the arm stops
  {"op": "act", "action": ..., "nonce": n} n comes from the last pong, works once, for 1 s
  {"op": "stop"}
The laptop's clock is never trusted: freshness is judged with the Pi's own nonce.
"""
import argparse
import hmac
import json
import secrets
import socket
import time

# Edit here, on the Pi. The laptop can only choose a name from this list.
ACTIONS = {
    "TURN_LEFT": (1, 10.0),    # (joint 1-6, relative move in degrees)
    "TURN_RIGHT": (1, -10.0),
}
SPEED = 20            # 1-100
MAX_OFFSET = 30.0     # degrees from the pose at start-up, per joint
MAX_STEP = 15.0
JOINT_LIMIT = 150.0   # conservative absolute limit for every joint
LINK_TIMEOUT = 2.0
NONCE_LIFE = 1.0


class DryRobot:
    """Same calls as pymycobot.MyCobot280, without a robot."""

    def __init__(self):
        self.angles = [0.0] * 6

    def get_angles(self):
        return list(self.angles)

    def send_angle(self, joint, degree, speed, _async=False):
        self.angles[joint - 1] = degree
        print(f"[dry run] joint {joint} -> {degree:.1f} deg, speed {speed}", flush=True)

    def is_moving(self):
        return 0

    def stop(self):
        print("[dry run] stop", flush=True)


class Arm:
    def __init__(self, robot):
        self.robot = robot
        self.home = self.read()
        if self.home is None:
            raise SystemExit("Cannot read the joint angles. Is the arm powered on?")

    def read(self):
        for _ in range(5):
            angles = self.robot.get_angles()
            if isinstance(angles, list) and len(angles) == 6:
                return angles
            time.sleep(0.1)
        return None

    def act(self, name):
        """Return ok or the reason for refusing."""
        if name not in ACTIONS:
            return "unknown_action"
        joint, delta = ACTIONS[name]
        if abs(delta) > MAX_STEP:
            return "step_too_large"
        if self.robot.is_moving() != 0:  # 1 = moving, -1 = no valid answer
            return "busy"
        angles = self.read()
        if angles is None:
            return "no_angles"
        target = angles[joint - 1] + delta
        if abs(target - self.home[joint - 1]) > MAX_OFFSET + 0.5 or abs(target) > JOINT_LIMIT:
            return "limit"
        self.robot.send_angle(joint, round(target, 2), SPEED, _async=True)
        return "ok"

    def stop(self):
        self.robot.stop()


def serve_client(conn, arm, token):
    """Handle one laptop until it leaves or goes silent. The arm is always stopped after."""
    conn.settimeout(LINK_TIMEOUT)
    trusted, nonce, issued = False, None, 0.0
    try:
        with conn, conn.makefile("r", encoding="utf-8") as lines:
            while True:
                line = lines.readline(1000)
                if not line:
                    return "closed"
                message = json.loads(line)
                op, reply = message.get("op"), {}
                if op == "hello":
                    trusted = hmac.compare_digest(str(message.get("token", "")).encode(), token.encode())
                    reply = {"status": "ok" if trusted else "denied"}
                elif not trusted:
                    reply = {"status": "denied"}
                elif op == "ping":
                    nonce, issued = secrets.token_hex(8), time.monotonic()
                    reply = {"status": "ok", "nonce": nonce}
                elif op == "stop":
                    arm.stop()
                    reply = {"status": "ok"}
                elif op == "act":
                    fresh = nonce and message.get("nonce") == nonce and time.monotonic() - issued < NONCE_LIFE
                    nonce = None
                    reply = {"status": arm.act(message.get("action")) if fresh else "stale"}
                    print(f"{message.get('action')}: {reply['status']}", flush=True)
                conn.sendall((json.dumps(reply) + "\n").encode())
                if reply.get("status") == "denied":
                    return "denied"
    except socket.timeout:
        return "link_timeout"
    except (OSError, ValueError, AttributeError) as error:
        return f"error: {error}"
    finally:
        if trusted:
            arm.stop()


def serve(arm, token, host, port, ready=None):
    with socket.create_server((host, port)) as server:
        print(f"Listening on {server.getsockname()}", flush=True)
        if ready:
            ready(server.getsockname()[1])
        while True:
            conn, address = server.accept()
            print("Laptop connected:", address[0], flush=True)
            print("Laptop gone:", serve_client(conn, arm, token), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token", required=True, help="same secret as on the laptop")
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--serial", default="/dev/ttyAMA0")
    parser.add_argument("--baud", type=int, default=1000000)
    args = parser.parse_args()
    if len(args.token) < 8:
        parser.error("use a token of at least 8 characters")
    if args.enable_motion:
        from pymycobot import MyCobot280
        robot = MyCobot280(args.serial, args.baud)
        time.sleep(0.5)
        print("MOTION ENABLED. Keep the area clear and a hand on the power switch.", flush=True)
    else:
        robot = DryRobot()
        print("Dry run: the arm will not move. Add --enable-motion to move it.", flush=True)
    try:
        serve(Arm(robot), args.token, args.host, args.port)
    except KeyboardInterrupt:
        robot.stop()


if __name__ == "__main__":
    main()
