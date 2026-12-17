"""Run a named chain of poses on an arm backend, one verified step at a time.

The runner works on a background thread so the acquisition loop keeps reading
data, and so a gate STOP or Ctrl+C can abort the chain between and during steps.
Every step passes ``PoseVerifier`` first: joint limits, a speed cap, and a cap
on how far any joint may travel in one step. A rejected step aborts the chain.
"""

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol

N_JOINTS = 6


@dataclass(frozen=True)
class Pose:
    name: str
    angles_deg: tuple[float, ...]


class ArmBackend(Protocol):
    def current_angles(self) -> tuple[float, ...] | None: ...
    def move_to(self, angles_deg: tuple[float, ...], speed: int) -> None: ...
    def wait_until_reached(
        self, angles_deg: tuple[float, ...], timeout_s: float, abort: threading.Event
    ) -> bool: ...
    def stop(self) -> None: ...


class PoseVerifier:
    def __init__(
        self,
        joint_min_deg: list[float],
        joint_max_deg: list[float],
        max_speed: int,
        max_step_deg: float,
    ):
        if len(joint_min_deg) != N_JOINTS or len(joint_max_deg) != N_JOINTS:
            raise ValueError(f"joint limits need {N_JOINTS} values each")
        if any(lo >= hi for lo, hi in zip(joint_min_deg, joint_max_deg)):
            raise ValueError("each joint minimum must be below its maximum")
        if not 1 <= max_speed <= 100 or max_step_deg <= 0:
            raise ValueError("max_speed must be 1-100 and max_step_deg positive")
        self.joint_min_deg = joint_min_deg
        self.joint_max_deg = joint_max_deg
        self.max_speed = max_speed
        self.max_step_deg = max_step_deg

    def check(
        self, previous: tuple[float, ...] | None, target: Pose, speed: int
    ) -> str | None:
        """Return None if the step is allowed, otherwise the rejection reason."""
        angles = target.angles_deg
        if len(angles) != N_JOINTS or not all(math.isfinite(a) for a in angles):
            return "malformed_pose"
        for joint, (angle, lo, hi) in enumerate(
            zip(angles, self.joint_min_deg, self.joint_max_deg), start=1
        ):
            if not lo <= angle <= hi:
                return f"joint{joint}_out_of_limits"
        if not 1 <= speed <= self.max_speed:
            return "speed_above_limit"
        if previous is None:
            return "unknown_start_position"
        travel = max(abs(a - b) for a, b in zip(angles, previous))
        if travel > self.max_step_deg:
            return "step_too_large"
        return None


class DryRunArm:
    """Pretends to move: logs each command and waits a simulated travel time."""

    def __init__(
        self,
        start_deg: tuple[float, ...] = (0.0,) * N_JOINTS,
        deg_per_s: float = 60.0,
        log: Callable[[str], None] = print,
    ):
        self._angles = tuple(start_deg)
        self._travel_s = 0.0
        self.deg_per_s = deg_per_s
        self.log = log

    def current_angles(self) -> tuple[float, ...] | None:
        return self._angles

    def move_to(self, angles_deg: tuple[float, ...], speed: int) -> None:
        travel = max(abs(a - b) for a, b in zip(angles_deg, self._angles))
        self._travel_s = travel / self.deg_per_s
        self._angles = tuple(angles_deg)
        self.log(f"  [dry-run arm] send_angles({list(angles_deg)}, speed={speed})")

    def wait_until_reached(self, angles_deg, timeout_s, abort) -> bool:
        return not abort.wait(min(self._travel_s, timeout_s))

    def stop(self) -> None:
        self.log("  [dry-run arm] stop()")


class SequenceRunner:
    def __init__(
        self,
        backend: ArmBackend,
        verifier: PoseVerifier,
        poses: dict[str, Pose],
        speed: int,
        step_timeout_s: float = 8.0,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.backend = backend
        self.verifier = verifier
        self.poses = poses
        self.speed = speed
        self.step_timeout_s = step_timeout_s
        self.log = log
        self.clock = clock
        self._abort = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_outcome: str | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def resolve(self, names: list[str]) -> list[Pose]:
        missing = [name for name in names if name not in self.poses]
        if missing:
            raise ValueError(f"unknown poses in sequence: {', '.join(missing)}")
        return [self.poses[name] for name in names]

    def run(self, names: list[str]) -> str:
        """Run the chain on the calling thread; return 'completed' or the abort reason."""
        steps = self.resolve(names)
        self._abort.clear()
        started = self.clock()
        position = self.backend.current_angles()
        for number, pose in enumerate(steps, start=1):
            if self._abort.is_set():
                return self._finish("aborted", started)
            reason = self.verifier.check(position, pose, self.speed)
            if reason is not None:
                self.log(f"step {number}/{len(steps)} pose={pose.name} REJECTED reason={reason}")
                return self._finish(f"rejected:{reason}", started)
            self.log(f"step {number}/{len(steps)} pose={pose.name}")
            self.backend.move_to(pose.angles_deg, self.speed)
            if not self.backend.wait_until_reached(
                pose.angles_deg, self.step_timeout_s, self._abort
            ):
                self.backend.stop()
                reason = "aborted" if self._abort.is_set() else "step_timeout"
                return self._finish(reason, started)
            position = pose.angles_deg
        return self._finish("completed", started)

    def _finish(self, outcome: str, started: float) -> str:
        self.last_outcome = outcome
        self.log(f"sequence {outcome} in {self.clock() - started:.1f}s")
        return outcome

    def start(self, names: list[str]) -> bool:
        """Run the chain in the background. Return False if one is already running."""
        if self.busy:
            return False
        self.resolve(names)  # fail fast on typos, before the thread starts
        self._thread = threading.Thread(
            target=self.run, args=(names,), name="pose-sequence", daemon=True
        )
        self._thread.start()
        return True

    def abort(self) -> None:
        self._abort.set()
        if self.busy:
            self.backend.stop()

    def join(self, timeout_s: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout_s)
