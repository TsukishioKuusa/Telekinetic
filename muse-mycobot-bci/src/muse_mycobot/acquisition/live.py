"""Real-time acquisition: sources that push samples while the pipeline runs.

A source runs on its own thread and puts ``SampleChunk`` objects on a queue.
``WindowAssembler`` turns the incoming chunks into the same one-second
``EEGWindow`` objects that the CSV replay produces, so the decoder and the gate
are shared by replay and live runs. A future Muse 2 source only has to provide
``start``, ``read`` and ``stop``.
"""

import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from muse_mycobot.acquisition.replay import CHANNELS
from muse_mycobot.types import EEGWindow


@dataclass(frozen=True)
class SampleChunk:
    times_s: NDArray[np.float64]  # shape (n,), seconds since session start
    samples_uv: NDArray[np.float64]  # shape (channels, n), microvolts


@dataclass(frozen=True)
class SecondPlan:
    """Ground truth for one second of the simulated wearer."""

    alpha: bool
    clench_offset_s: float | None  # clench start within the second, if any
    role: str  # idle, alpha, confirm_clench, confirm_rest, confirm_alpha


# How strongly a clench shows on each channel: TP9/TP10 sit over the jaw muscles.
CLENCH_GAIN = {"TP9": 1.0, "AF7": 0.3, "AF8": 0.3, "TP10": 1.0}


class RandomEEGSource:
    """Synthetic 4-channel EEG produced in real time by a random generator.

    Each second is background noise, plus with ``alpha_probability`` a 10 Hz
    rhythm that mimics eyes-closed alpha, plus with
    ``spontaneous_clench_probability`` an unprompted jaw clench (an EMG-like
    noise burst, strongest on TP9/TP10). Noise alone sometimes scores above the
    alpha threshold, a natural stand-in for decoder false triggers.

    With ``user_confirms`` set to "clench" or "neural", the simulated wearer
    confirms an alpha selection with ``confirm_probability``: a clench in the
    next second, or one second of rest followed by alpha again. ``plan`` keeps
    the ground truth of every generated second.
    """

    def __init__(
        self,
        sample_rate_hz: int = 256,
        chunk_size: int = 16,
        alpha_probability: float = 0.3,
        noise_uv: float = 5.0,
        alpha_uv: float = 20.0,
        user_confirms: str | None = None,
        confirm_probability: float = 0.8,
        spontaneous_clench_probability: float = 0.05,
        clench_uv: float = 30.0,
        clench_duration_s: float = 0.4,
        seed: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if sample_rate_hz <= 0 or chunk_size <= 0:
            raise ValueError("sample_rate_hz and chunk_size must be positive")
        for name, value in (
            ("alpha_probability", alpha_probability),
            ("confirm_probability", confirm_probability),
            ("spontaneous_clench_probability", spontaneous_clench_probability),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if user_confirms not in (None, "none", "clench", "neural"):
            raise ValueError("user_confirms must be none, clench or neural")
        if not 0 < clench_duration_s <= 0.5:
            raise ValueError("clench_duration_s must be in (0, 0.5]")
        self.sample_rate_hz = sample_rate_hz
        self.chunk_size = chunk_size
        self.alpha_probability = alpha_probability
        self.noise_uv = noise_uv
        self.alpha_uv = alpha_uv
        self.user_confirms = None if user_confirms == "none" else user_confirms
        self.confirm_probability = confirm_probability
        self.spontaneous_clench_probability = spontaneous_clench_probability
        self.clench_uv = clench_uv
        self.clench_duration_s = clench_duration_s
        self.clench_gain = np.array([CLENCH_GAIN[name] for name in CHANNELS])[:, None]
        self.clock = clock
        self._rng = np.random.default_rng(seed)
        self.plan: list[SecondPlan] = []
        self._forced: dict[int, SecondPlan] = {}
        self._queue: queue.Queue[SampleChunk] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _clench_offset(self) -> float:
        return float(self._rng.uniform(0.15, 1.0 - self.clench_duration_s - 0.1))

    def _plan_next(self, second: int) -> SecondPlan:
        if second in self._forced:
            return self._forced.pop(second)
        alpha = bool(self._rng.random() < self.alpha_probability)
        clench = bool(self._rng.random() < self.spontaneous_clench_probability)
        plan = SecondPlan(alpha, self._clench_offset() if clench else None,
                          "alpha" if alpha else "idle")
        if alpha and self.user_confirms and self._rng.random() < self.confirm_probability:
            if self.user_confirms == "clench":
                self._forced[second + 1] = SecondPlan(
                    False, self._clench_offset(), "confirm_clench")
            else:
                self._forced[second + 1] = SecondPlan(False, None, "confirm_rest")
                self._forced[second + 2] = SecondPlan(True, None, "confirm_alpha")
        return plan

    def plan_for(self, second: int) -> SecondPlan:
        while len(self.plan) <= second:
            self.plan.append(self._plan_next(len(self.plan)))
        return self.plan[second]

    def make_chunk(self, first_index: int, count: int) -> SampleChunk:
        indices = np.arange(first_index, first_index + count)
        times = indices / self.sample_rate_hz
        samples = self._rng.normal(0.0, self.noise_uv, size=(len(CHANNELS), count))
        plans = [self.plan_for(math.floor(t)) for t in times]
        alpha = np.array([p.alpha for p in plans])
        samples += alpha * self.alpha_uv * np.sin(2 * np.pi * 10.0 * times)
        clench = np.array([
            p.clench_offset_s is not None
            and 0 <= (t % 1.0) - p.clench_offset_s < self.clench_duration_s
            for p, t in zip(plans, times)
        ])
        if clench.any():
            burst = self._rng.normal(0.0, self.clench_uv, size=(len(CHANNELS), count))
            samples += clench * self.clench_gain * burst
        return SampleChunk(times, samples)

    def _run(self) -> None:
        started = self.clock()
        index = 0
        while not self._stop.is_set():
            index_after = index + self.chunk_size
            # Wait until the last sample of this chunk "exists" in real time.
            delay = started + index_after / self.sample_rate_hz - self.clock()
            if delay > 0 and self._stop.wait(delay):
                break
            self._queue.put(self.make_chunk(index, self.chunk_size))
            index = index_after

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("source already started")
        self._thread = threading.Thread(target=self._run, name="random-eeg", daemon=True)
        self._thread.start()

    def read(self, timeout_s: float) -> SampleChunk | None:
        """Return the next chunk, or None if nothing arrived within the timeout."""
        try:
            return self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class WindowAssembler:
    """Collect streamed samples into one-second windows aligned to whole seconds."""

    def __init__(self, sample_rate_hz: int = 256, channels: tuple[str, ...] = CHANNELS):
        self.sample_rate_hz = sample_rate_hz
        self.channels = channels
        self._second: int | None = None
        self._times: list[float] = []
        self._samples: list[NDArray[np.float64]] = []

    def _emit(self) -> EEGWindow:
        times = np.asarray(self._times, dtype=np.float64)
        if self._samples:
            samples = np.concatenate(self._samples, axis=1)
        else:
            samples = np.empty((len(self.channels), 0), dtype=np.float64)
        window = EEGWindow(
            channel_names=self.channels,
            samples_uv=samples,
            sample_rate_hz=float(self.sample_rate_hz),
            sample_times_s=times,
            start_time_s=float(self._second),
            end_time_s=float(self._second + 1),
        )
        self._times, self._samples = [], []
        return window

    def push(self, chunk: SampleChunk) -> list[EEGWindow]:
        """Add a chunk; return the windows that it completed (usually 0 or 1)."""
        completed = []
        seconds = np.floor(chunk.times_s).astype(int)
        for second in np.unique(seconds):
            mask = seconds == second
            if self._second is not None and second != self._second:
                completed.append(self._emit())
            self._second = int(second)
            self._times.extend(chunk.times_s[mask].tolist())
            self._samples.append(chunk.samples_uv[:, mask])
        return completed
