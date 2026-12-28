"""Send commands to Minh's arm API on the Pi instead of running arm_server.py.

The API (``arm_api.py``, reached through ``cam_server.py`` at
``http://<pi>:8081/api``) takes one small command at a time on ``POST /cmd``
and plans and checks every motion itself. ``GET /state`` reports whether it is
busy and the outcome of the last command. One named sequence here is a list of
those commands, sent one after another; a refusal, an error or a stop ends it.

The API has no watchdog, so this side never queues more than one command: if
this program dies, the arm finishes at most the small step it is on.
"""

import json
import queue
import threading
import time
import urllib.error
import urllib.request

ALLOWED_OPS = {"jog", "joint", "goto", "gripper", "home", "rest"}
MAX_STEER_STEP_DEG = 6.0  # the API runs up to 6 degrees as one uninterrupted step


def check_sequences(sequences: dict) -> dict[str, list[dict]]:
    checked = {}
    for name, steps in sequences.items():
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"arm_api sequence {name!r} must be a non-empty list")
        for step in steps:
            if not isinstance(step, dict) or step.get("op") not in ALLOWED_OPS:
                raise ValueError(f"arm_api sequence {name!r}: op must be one of "
                                 f"{sorted(ALLOWED_OPS)}, got {step!r}")
        checked[name] = [dict(step) for step in steps]
    return checked


def _http(method: str, url: str, body: dict | None, timeout_s: float) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:  # 4xx/5xx still carry a JSON body
        try:
            return error.code, json.loads(error.read() or b"{}")
        except ValueError:
            return error.code, {}


class ArmApiLink:
    def __init__(self, base_url: str, sequences: dict, http=_http, timeout_s: float = 5.0,
                 poll_s: float = 0.4, step_timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.sequences = check_sequences(sequences)
        self._http = http
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.step_timeout_s = step_timeout_s
        self._replies: queue.Queue[dict] = queue.Queue()
        self._cancel = threading.Event()
        self._seq = 0
        self._running: int | None = None
        self._angles: list[float] | None = None  # measured after the latest step
        self.alive = True
        status, state = self._call("GET", "/state")
        if status != 200 or "busy" not in state:
            raise ConnectionError(f"arm API at {self.base_url} did not answer /state")

    def _call(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        try:
            return self._http(method, self.base_url + path, body, self.timeout_s)
        except (OSError, ValueError) as error:
            self.alive = False
            return 0, {"msg": f"no answer: {error}"}

    def _finish(self, seq: int, status: str, reason: str) -> None:
        self._running = None
        reply = {"seq": seq, "status": status, "reason": reason}
        if status == "done" and self._angles:
            reply["angles"] = self._angles
        self._replies.put(reply)

    def _wait_idle(self) -> str | None:
        """Poll /state until the API is idle; return its message, or None on failure."""
        deadline = time.monotonic() + self.step_timeout_s
        while time.monotonic() < deadline:
            status, state = self._call("GET", "/state")
            if status != 200:
                return None
            if not state.get("busy"):
                self._angles = state.get("angles")  # the API re-reads them before it is idle
                return str(state.get("msg", ""))
            time.sleep(self.poll_s)
        return None

    def _run(self, seq: int, steps: list[dict]) -> None:
        for i, step in enumerate(steps, 1):
            if self._cancel.is_set():
                return self._finish(seq, "stopped", "stop")
            status, reply = self._call("POST", "/cmd", step)
            if status != 202:
                return self._finish(seq, "rejected",
                                    f"step {i}: {reply.get('msg') or reply.get('error') or status}")
            if self._cancel.is_set():  # stop arrived while the step was being accepted
                self.stop()
                return self._finish(seq, "stopped", "stop")
            message = self._wait_idle()
            if message is None:
                self.stop()
                return self._finish(seq, "stopped", f"step {i}: lost the arm API")
            if self._cancel.is_set():
                return self._finish(seq, "stopped", "stop")
            if message.startswith(("refused", "error")):
                return self._finish(seq, "rejected", f"step {i}: {message}")
        self._finish(seq, "done", f"{len(steps)} steps")

    def send(self, command: str) -> bool:
        """Start a named sequence; return False if one is still running."""
        if self._running is not None:
            return False
        self._seq += 1
        steps = self.sequences.get(command)
        if steps is None:
            self._replies.put({"seq": self._seq, "status": "rejected",
                               "reason": f"unknown sequence {command!r}"})
            return True
        self._start(steps)
        return True

    def move_joint(self, joint: int, delta_deg: float) -> bool:
        """One small joint step (head steering); return False if the arm is still busy."""
        if joint not in range(1, 7) or not abs(delta_deg) <= MAX_STEER_STEP_DEG:
            raise ValueError(f"steering step refused: joint {joint}, {delta_deg} deg")
        if self._running is not None:
            return False
        self._seq += 1
        self._start([{"op": "joint", "j": joint, "delta": delta_deg}])
        return True

    def angles(self) -> list[float] | None:
        """The arm's six joint angles, or None if it is busy or does not know them."""
        status, state = self._call("GET", "/state")
        angles = state.get("angles")
        if status != 200 or state.get("busy") or not angles or len(angles) != 6:
            return None
        return [float(angle) for angle in angles]

    def _start(self, steps: list[dict]) -> None:
        self._running = self._seq
        self._cancel.clear()
        threading.Thread(target=self._run, args=(self._seq, steps),
                         name="arm-api", daemon=True).start()

    def stop(self) -> None:
        self._cancel.set()
        self._call("POST", "/cmd", {"op": "stop"})

    def replies(self) -> list[dict]:
        replies = []
        while True:
            try:
                replies.append(self._replies.get_nowait())
            except queue.Empty:
                return replies

    def close(self) -> None:
        self._cancel.set()
