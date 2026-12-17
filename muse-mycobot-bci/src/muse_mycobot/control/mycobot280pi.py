"""myCobot 280 Pi backend for SequenceRunner. Pending hardware verification.

pymycobot is imported only when this backend is created, so the default
install and the dry-run paths never load it. Install it on the Pi with
``pip install -e ".[robot]"``. Verify the port and baud rate for your robot
(Elephant Robotics' example uses /dev/ttyAMA0 at 1000000 baud).
"""

import threading
import time


class MyCobot280PiAdapter:
    def __init__(self, port: str, baudrate: int, tolerance_deg: float = 5.0):
        try:
            from pymycobot import MyCobot280
        except ImportError as exc:
            raise RuntimeError(
                'pymycobot is not installed; run: pip install -e ".[robot]"'
            ) from exc
        self._arm = MyCobot280(port, baudrate)
        self.tolerance_deg = tolerance_deg
        time.sleep(0.5)  # let the serial link settle before the first query

    def current_angles(self) -> tuple[float, ...] | None:
        angles = self._arm.get_angles()
        if not isinstance(angles, list) or len(angles) != 6:
            return None  # the driver returns -1 or [] when the read fails
        return tuple(float(a) for a in angles)

    def move_to(self, angles_deg: tuple[float, ...], speed: int) -> None:
        self._arm.send_angles(list(angles_deg), speed)

    def wait_until_reached(self, angles_deg, timeout_s, abort: threading.Event) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if abort.wait(0.1):
                return False
            current = self.current_angles()
            if current is not None and all(
                abs(a - b) <= self.tolerance_deg for a, b in zip(current, angles_deg)
            ):
                return True
        return False

    def stop(self) -> None:
        self._arm.stop()
