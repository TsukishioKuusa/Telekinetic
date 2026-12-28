"""Hand position in front of the webcam -> small joint steps.

An open hand is both key 2 and the joystick: its distance from the place where
driving started, in hand lengths, gives direction and step size. A fist stops
the drive; a hand that leaves the picture does too (``stale``). A half-open
hand moves nothing.
"""

import numpy as np

from muse_mycobot.control.steering import JointSteering


class HandSteering(JointSteering):
    starts_on_clench = False
    unit = " lần bàn tay"
    names = {"left": "TRÁI", "right": "PHẢI", "up": "LÊN", "down": "XUỐNG"}
    texts = {
        "level": "tay ở giữa: robot đứng yên",
        "selected": "Mở mắt, GIƠ bàn tay xòe trước camera (đang giơ sẵn thì nắm lại rồi xòe ra) để bắt đầu lái",
        "hold": "Đã thấy bàn tay. Giữ YÊN khoảng nửa giây...",
        "how": "Đưa bàn tay ra khỏi vòng tròn để lái; NẮM TAY, hạ tay hoặc nghiến răng để dừng",
        "again": "nhắm mắt, nghe bíp rồi giơ bàn tay",
        "stale": "không thấy bàn tay", "not_still": "bàn tay chưa giữ yên",
        "word": "bàn tay",
    }

    def __init__(self, left: dict, up: dict, dead_zone_hands: float = 0.6,
                 full_hands: float = 1.8, min_step_deg: float = 2.0, max_step_deg: float = 5.0,
                 show_s: float = 0.4, away_s: float = 0.15, neutral_s: float = 0.5, still_hands: float = 0.12,
                 fist_s: float = 0.2, stale_s: float = 0.5, smooth_s: float = 0.12):
        super().__init__(left, up, dead_zone_hands, full_hands, min_step_deg, max_step_deg)
        self.show_s, self.neutral_s, self.fist_s = show_s, neutral_s, fist_s
        self.still_hands, self.stale_s, self.smooth_s = still_hands, stale_s, smooth_s
        self._times = np.empty(0)
        self._rows = np.empty((0, 4))
        self._begin = 0.0
        self.away_s = away_s
        self._selection: float | None = None
        self._was_away = False
        self.waiting_for_hand = False

    def push(self, times: np.ndarray, rows: np.ndarray) -> None:
        self._times = np.concatenate([self._times, times])
        self._rows = np.concatenate([self._rows, rows])
        keep = self._times > self._times[-1] - 2.0
        self._times, self._rows = self._times[keep], self._rows[keep]

    def _seen(self) -> np.ndarray:
        return np.isfinite(self._rows[:, 0])

    def stale(self, now: float) -> bool:
        seen = self._times[self._seen()]
        return not len(seen) or now - seen[-1] > self.stale_s

    def in_view(self) -> bool:
        """A hand is in most of the last 0.3 s of pictures."""
        if not len(self._times):
            return False
        recent = self._times > self._times[-1] - 0.3
        return bool(self._seen()[recent].mean() > 0.5)

    def _held(self, since: float, seconds: float, fingers) -> bool:
        """Every frame of the last ``seconds`` shows a hand that satisfies ``fingers``."""
        if not len(self._times) or self._times[-1] - since < seconds:
            return False
        recent = self._times >= self._times[-1] - seconds
        rows = self._rows[recent]
        spans = self._times[-1] - self._times[recent][0] >= 0.6 * seconds
        return bool(spans and len(rows) >= 3 and np.isfinite(rows).all() and fingers(rows[:, 3]))

    def key2(self, selected_at: float | None) -> bool:
        """An open hand held up for ``show_s``, raised or opened after key 1 was accepted.

        A hand that was already open does not count: otherwise a hand resting in
        the picture would confirm every false alarm of key 1.
        """
        self.waiting_for_hand = selected_at is not None
        if selected_at != self._selection:
            self._selection, self._was_away = selected_at, False
        if selected_at is None or not len(self._times):
            return False
        recent = self._times >= max(selected_at, self._times[-1] - self.away_s)
        if (self._times[-1] - selected_at >= self.away_s and recent.sum() >= 3
                and (self._rows[recent, 3] != 4).all()):  # NaN (no hand) counts as away
            self._was_away = True
        return self._was_away and self._held(selected_at, self.show_s, lambda n: (n == 4).all())

    def stop_reason(self) -> str | None:
        return "fist" if self._held(self._begin, self.fist_s, lambda n: (n == 0).all()) else None

    def begin(self, now: float) -> None:
        self.neutral = None
        self._begin = now

    def find_neutral(self, now: float) -> bool:
        if not self._held(self._begin, self.neutral_s, lambda n: (n >= 3).all()):
            return False
        rows = self._rows[self._times >= self._times[-1] - self.neutral_s]
        size = float(np.median(rows[:, 2]))
        if rows[:, :2].std(axis=0).max() > self.still_hands * size:
            return False
        self.neutral = np.array([*rows[:, :2].mean(axis=0), size])
        return True

    def offset(self) -> tuple[float, float]:
        """(right, up) distance from the start, in hand lengths; 0 unless the hand is open."""
        rows = self._rows[self._times > self._times[-1] - self.smooth_s]
        if not np.isfinite(rows).all() or rows[-1, 3] < 3:
            return 0.0, 0.0
        x, y = rows[:, :2].mean(axis=0)
        x0, y0, size = self.neutral
        return float((x - x0) / size), float((y0 - y) / size)  # picture y grows downwards
