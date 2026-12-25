"""Synthetic Muse-like EEG for tests: noise, eyes-closed alpha, jaw clenches."""

import numpy as np

from muse_mycobot.acquisition.stream import SampleChunk

FS = 256
T0 = 1000.123  # LSL time stamps start at an arbitrary offset


def make_stream(seconds, alpha=(), clench=(), seed=0, noise_uv=5.0, t0=T0):
    """``alpha``: (start, end) pairs in seconds; ``clench``: burst start times."""
    rng = np.random.default_rng(seed)
    times = t0 + np.arange(int(seconds * FS)) / FS
    elapsed = times - t0
    samples = rng.normal(0.0, noise_uv, size=(4, len(times)))
    for start, end in alpha:
        on = (elapsed >= start) & (elapsed < end)
        samples[:, on] += 20.0 * np.sin(2 * np.pi * 10.0 * elapsed[on])
    for start in clench:
        on = (elapsed >= start) & (elapsed < start + 0.4)
        burst = rng.normal(0.0, 30.0, size=(4, on.sum()))
        samples[:, on] += burst * np.array([1.0, 0.3, 0.3, 1.0])[:, None]
    return times, samples


def chunks(times, samples, size=12):
    for first in range(0, len(times), size):
        yield SampleChunk(times[first:first + size], samples[:, first:first + size])


class Clock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


class FakeSource:
    """Delivers chunks as if in real time; the clock follows the data."""

    def __init__(self, times, samples, latency_s=0.01):
        self.clock = Clock(times[0])
        self._chunks = list(chunks(times, samples))
        self.latency_s = latency_s
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def read(self, timeout_s):
        if not self._chunks:
            self.clock.now += timeout_s
            return None
        chunk = self._chunks.pop(0)
        self.clock.now = max(self.clock.now, chunk.times_s[-1] + self.latency_s)
        return chunk

    def stop(self):
        self.stopped = True
