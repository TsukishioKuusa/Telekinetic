"""Hand position from a webcam: MediaPipe finds 21 hand points in every frame.

A background thread reads the camera; pictures are only processed in memory and
never saved. Each frame gives one row: x, y (palm centre, pixels, mirrored so
that the wearer's right is right), size (wrist to middle knuckle, pixels) and
the number of straight fingers (0-4, thumb not counted). No hand gives NaN.
"""

import hashlib
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
PALM = [0, 5, 9, 13, 17]  # wrist and the four knuckles
STRAIGHT_RATIO = 1.1  # fingertip farther from the wrist than the middle joint
NO_HAND = (np.nan,) * 4


def hand_row(points: np.ndarray) -> tuple[float, float, float, int]:
    """(x, y, size, straight fingers) from 21 points in pixels."""
    wrist = points[0]
    reach = np.linalg.norm(points - wrist, axis=1)
    fingers = sum(reach[k + 3] > STRAIGHT_RATIO * reach[k + 1] for k in (5, 9, 13, 17))
    x, y = points[PALM].mean(axis=0)
    return float(x), float(y), float(reach[9]), int(fingers)


def pick_hand(rows: list[tuple], last: tuple | None) -> tuple | None:
    """Follow the same hand; without one to follow, take the largest (nearest).

    A hand that appears far from the followed one is someone else's or the
    other hand, so it is not taken over.
    """
    if not rows:
        return None
    if last is None:
        return max(rows, key=lambda row: row[2])
    nearest = min(rows, key=lambda row: np.hypot(row[0] - last[0], row[1] - last[1]))
    far = np.hypot(nearest[0] - last[0], nearest[1] - last[1]) > 1.5 * last[2]
    return None if far else nearest


def ensure_model(path: Path) -> Path:
    if not path.exists():
        print(f"downloading the hand model (8 MB) to {path}")
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise RuntimeError("the downloaded hand model is not the expected file")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


class HandSource:
    FORGET_S = 0.5  # after this long without the hand, any hand may be followed

    def __init__(self, camera: int = 0, model_path: str = "models/hand_landmarker.task",
                 preview: bool = True):
        self.camera, self.model_path, self.preview = camera, Path(model_path), preview
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._rows: list[tuple] = []
        self._frame = None
        self._error: str | None = None
        self._thread = None

    def start(self, source_id: str, clock) -> None:
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise RuntimeError('hand control needs: pip install -e ".[vision]"') from exc
        self._cv2, self._mp, self._clock = cv2, mp, clock
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ensure_model(self.model_path))),
                running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self._capture = cv2.VideoCapture(self.camera)
        ok, frame = self._capture.read()
        if not ok:
            self._capture.release()
            raise RuntimeError(
                f"cannot read camera {self.camera}: allow the camera for this terminal app in "
                "System Settings > Privacy & Security > Camera, or try --camera 1")
        print(f"camera {self.camera}: {frame.shape[1]}x{frame.shape[0]}")
        self._thread = threading.Thread(target=self._watch, name="hand-camera", daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        last, last_t, began = None, -np.inf, time.monotonic()
        try:
            while not self._stop.is_set():
                ok, frame = self._capture.read()
                now = self._clock()
                if not ok:
                    raise RuntimeError("the camera stopped sending pictures")
                frame = self._cv2.flip(frame, 1)
                rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                found = self._landmarker.detect_for_video(
                    image, int((time.monotonic() - began) * 1000))
                scale = np.array([frame.shape[1], frame.shape[0]])
                rows = [hand_row(np.array([[p.x, p.y] for p in hand]) * scale)
                        for hand in found.hand_landmarks]
                if now - last_t > self.FORGET_S:
                    last = None
                row = pick_hand(rows, last)
                if row is not None:
                    last, last_t = row, now
                with self._lock:
                    self._rows.append((now, *(row or NO_HAND)))
                    self._frame = (frame, row)
        except Exception as error:  # reported by read() in the main thread
            self._error = str(error)

    def read(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self._error:
            raise RuntimeError(self._error)
        with self._lock:
            rows, self._rows = self._rows, []
        if not rows:
            return None
        data = np.array(rows, float)
        return data[:, 0], data[:, 1:]

    def show(self, steering, state: str) -> None:
        """Preview window: the hand, the dead zone and the current state."""
        with self._lock:
            latest, self._frame = self._frame, None
        if not self.preview or latest is None:
            return
        cv2, (frame, row) = self._cv2, latest
        color = {"WAIT": (160, 160, 160), "LEVEL": (0, 200, 255),
                 "COMBO": (255, 160, 0)}.get(state, (0, 220, 0))
        label = {"WAIT": "WAIT: close your eyes", "LEVEL": "HOLD STILL",
                 "COMBO": "COMBO RUNNING"}.get(state, "DRIVING")
        if state == "WAIT" and steering.waiting_for_hand:
            label = "SHOW YOUR OPEN HAND"
        if steering.neutral is not None and state == "DRIVE":
            x, y, size = steering.neutral
            cv2.circle(frame, (int(x), int(y)), int(size * steering.dead_zone), color, 2)
        if row is not None:
            cv2.circle(frame, (int(row[0]), int(row[1])), 12, color, -1)
        cv2.putText(frame, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
        cv2.imshow("muse-mycobot hand", frame)
        cv2.waitKey(1)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._capture.release()
            if not self._thread.is_alive():
                self._landmarker.close()
            if self.preview:
                self._cv2.destroyAllWindows()
            self._thread = None
