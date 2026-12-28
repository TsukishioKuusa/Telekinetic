"""Head tilt -> small joint steps.

Tilt is measured from gravity, relative to a neutral pose captured while the
head is still. Inside the dead zone nothing moves; beyond it the step grows
with the tilt. Only the axis tilted the most counts, so the arm never moves
diagonally. Gravity cannot show a turn of the head (yaw): tilt the ear towards
the shoulder, or the chin up and down.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Steer:
    direction: str  # left, right, up, down (the head's direction)
    tilt_deg: float
    joint: int
    delta_deg: float


class HeadSteering:
    def __init__(self, left: dict, up: dict, dead_zone_deg: float = 15.0,
                 full_tilt_deg: float = 35.0, min_step_deg: float = 2.0,
                 max_step_deg: float = 5.0, smooth_s: float = 0.25, neutral_s: float = 1.0,
                 still_deg: float = 3.0, stale_s: float = 0.5,
                 swap_left_right: bool = False, swap_up_down: bool = False):
        """``left``/``up``: {"joint", "sign", "range_deg": [min, max]} for a tilt that way."""
        if not 0 < dead_zone_deg < full_tilt_deg:
            raise ValueError("steering needs 0 < dead_zone_deg < full_tilt_deg")
        if not 0 < min_step_deg <= max_step_deg:
            raise ValueError("steering needs 0 < min_step_deg <= max_step_deg")
        for axis in (left, up):
            if axis["joint"] not in range(1, 7) or axis["sign"] not in (1, -1):
                raise ValueError("steering axis needs joint 1-6 and sign 1 or -1")
            if not axis["range_deg"][0] < axis["range_deg"][1]:
                raise ValueError("steering axis needs range_deg = [min, max]")
        if left["joint"] == up["joint"]:
            raise ValueError("left/right and up/down need different joints")
        self.left, self.up = left, up
        self.dead_zone_deg, self.full_tilt_deg = dead_zone_deg, full_tilt_deg
        self.min_step_deg, self.max_step_deg = min_step_deg, max_step_deg
        self.smooth_s, self.neutral_s = smooth_s, neutral_s
        self.still_deg, self.stale_s = still_deg, stale_s
        self.signs = (-1 if swap_left_right else 1, -1 if swap_up_down else 1)
        self.position = {left["joint"]: 0.0, up["joint"]: 0.0}  # joint angles, degrees
        self._times = np.empty(0)
        self._acc = np.empty((0, 3))
        self._begin = 0.0
        self.neutral: np.ndarray | None = None

    def push(self, times: np.ndarray, acc: np.ndarray) -> None:
        good = np.isfinite(acc).all(axis=1)
        self._times = np.concatenate([self._times, times[good]])
        self._acc = np.concatenate([self._acc, acc[good]])
        if len(self._times):
            keep = self._times > self._times[-1] - 2 * self.neutral_s
            self._times, self._acc = self._times[keep], self._acc[keep]

    def stale(self, now: float) -> bool:
        return not len(self._times) or now - self._times[-1] > self.stale_s

    def _angles(self, acc: np.ndarray) -> np.ndarray:
        """(right, up) tilt in degrees; the headband's axes are X forward, Y left, Z up."""
        x, y, z = acc[..., 0], acc[..., 1], acc[..., 2]
        right = np.degrees(np.arctan2(y, z)) * self.signs[0]
        up = np.degrees(np.arctan2(x, np.hypot(y, z))) * self.signs[1]
        return np.stack([right, up], axis=-1)

    def begin(self, now: float) -> None:
        """Forget the neutral pose and look for a new one in data from now on."""
        self.neutral = None
        self._begin = now

    def find_neutral(self, now: float) -> bool:
        """True once the head has been still for ``neutral_s`` since ``begin``."""
        if self.stale(now) or now - self._begin < self.neutral_s:
            return False
        recent = self._times >= max(self._begin, self._times[-1] - self.neutral_s)
        if self._times[-1] - self._times[recent][0] < 0.8 * self.neutral_s:
            return False
        angles = self._angles(self._acc[recent])
        if angles.std(axis=0).max() > self.still_deg:
            return False
        self.neutral = angles.mean(axis=0)
        return True

    def tilt(self) -> tuple[float, float]:
        """(right, up) tilt from neutral, degrees."""
        recent = self._times > self._times[-1] - self.smooth_s
        right, up = self._angles(self._acc[recent].mean(axis=0)) - self.neutral
        return float((right + 180) % 360 - 180), float(up)

    def steer(self) -> Steer | None:
        """The step the current tilt asks for; None inside the dead zone."""
        right, up = self.tilt()
        if abs(right) >= abs(up):
            size, axis, towards = abs(right), self.left, right < 0
            direction = "left" if towards else "right"
        else:
            size, axis, towards = abs(up), self.up, up > 0
            direction = "up" if towards else "down"
        if size < self.dead_zone_deg:
            return None
        share = min(1.0, (size - self.dead_zone_deg) / (self.full_tilt_deg - self.dead_zone_deg))
        step = self.min_step_deg + share * (self.max_step_deg - self.min_step_deg)
        return Steer(direction, size, axis["joint"],
                     round(step * axis["sign"] * (1 if towards else -1), 1))

    def start_from(self, angles: list[float], upright_deg: float = 15.0) -> str | None:
        """Take the arm's joint angles; return why steering is not allowed, or None.

        The joints that are not steered must be near 0 (upright): only then do
        the ranges describe the space the arm will sweep.
        """
        for joint, angle in enumerate(angles, 1):
            if joint not in self.position and abs(angle) > upright_deg:
                return f"joint {joint} is at {angle:.0f} deg: stand the arm up first"
        self.position = {joint: float(angles[joint - 1]) for joint in self.position}
        return None

    def in_range(self, steer: Steer) -> bool:
        """False if the step would leave the joint's range (moving back in is allowed)."""
        low, high = (self.left if steer.joint == self.left["joint"] else self.up)["range_deg"]
        after = self.position[steer.joint] + steer.delta_deg
        return after <= high if steer.delta_deg > 0 else after >= low

    def sent(self, steer: Steer) -> None:
        self.position[steer.joint] += steer.delta_deg
