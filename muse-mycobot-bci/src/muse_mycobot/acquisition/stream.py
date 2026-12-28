"""Live EEG: the LSL stream published by muse-eeg, cut into one-second windows.

``LSLSource`` reads the raw Muse 2 stream that ``muse-eeg/start_lsl.py``
publishes. Its time stamps come from ``pylsl.local_clock``, which is also the
session clock, so freshness checks compare like with like. Only a stream from
this computer is accepted: another computer's clock would not match.

Lost samples arrive as NaN, and longer interruptions as a jump in the time
stamps. Both are left in the windows so that signal validation reports them.
"""

import socket
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from muse_mycobot.acquisition.replay import CHANNELS
from muse_mycobot.types import EEGWindow


@dataclass(frozen=True)
class SampleChunk:
    times_s: NDArray[np.float64]  # shape (n,), session clock
    samples_uv: NDArray[np.float64]  # shape (4, n), CHANNELS order, microvolts


class WindowAssembler:
    """Cut the stream into back-to-back windows of exactly one second of samples.

    Windows are counted in samples rather than aligned to whole clock seconds,
    since LSL time stamps start at an arbitrary offset. A window is released
    only once the clock has passed its end, so the gate never sees a window
    that seems to come from the future.
    """

    def __init__(self, sample_rate_hz: int = 256):
        self.sample_rate_hz = sample_rate_hz
        self._times = np.empty(0)
        self._samples = np.empty((len(CHANNELS), 0))
        self._waiting: list[EEGWindow] = []

    def push(self, chunk: SampleChunk) -> None:
        self._times = np.concatenate([self._times, chunk.times_s])
        self._samples = np.concatenate([self._samples, chunk.samples_uv], axis=1)
        n = self.sample_rate_hz
        while len(self._times) >= n:
            times, self._times = self._times[:n], self._times[n:]
            samples, self._samples = self._samples[:, :n], self._samples[:, n:]
            start = float(times[0])
            self._waiting.append(EEGWindow(
                channel_names=CHANNELS,
                samples_uv=samples,
                sample_rate_hz=float(n),
                sample_times_s=times,
                start_time_s=start,
                end_time_s=start + 1.0,
            ))

    def pop_ready(self, now: float) -> list[EEGWindow]:
        ready = [w for w in self._waiting if w.end_time_s <= now]
        self._waiting = self._waiting[len(ready):]
        return ready


def _channel_labels(info) -> list[str]:
    channel = info.desc().child("channels").first_child()
    labels = []
    for _ in range(info.channel_count()):
        labels.append(channel.child_value("label"))
        channel = channel.next_sibling()
    return labels


def _short_host(name: str) -> str:
    return name.lower().split(".")[0]


class LSLSource:
    def __init__(
        self,
        source_id: str | None = None,
        sample_rate_hz: int = 256,
        resolve_timeout_s: float = 10.0,
        lsl=None,
        hostname: str | None = None,
    ):
        self.source_id = source_id
        self.sample_rate_hz = sample_rate_hz
        self.resolve_timeout_s = resolve_timeout_s
        self._lsl = lsl
        self._hostname = hostname or socket.gethostname()
        self._inlet = None
        self.clock = None  # set by start(): pylsl.local_clock

    def start(self) -> None:
        lsl = self._lsl
        if lsl is None:
            try:
                import pylsl as lsl
            except ImportError as exc:
                raise RuntimeError(
                    'pylsl is not installed; run: pip install -e ".[lsl]"'
                ) from exc
        if self.source_id is None:
            streams = lsl.resolve_byprop("type", "EEG", timeout=self.resolve_timeout_s)
        else:  # resolving returns at the first match, so ask for this stream only
            streams = lsl.resolve_bypred(f"type='EEG' and source_id='{self.source_id}'",
                                         timeout=self.resolve_timeout_s)
        matches = [
            s for s in streams
            if s.nominal_srate() == self.sample_rate_hz
            and _short_host(s.hostname()) == _short_host(self._hostname)
            and (self.source_id is None or s.source_id() == self.source_id)
        ]
        if len(matches) != 1:
            names = ", ".join(s.source_id() for s in matches)
            hint = "pass --lsl-source with one of: " + names if matches else (
                "start muse-eeg/start_lsl.py first and wait for 'Streaming EEG'")
            raise RuntimeError(
                f"found {len(matches)} {self.sample_rate_hz} Hz EEG streams on this computer; "
                + hint
            )
        inlet = lsl.StreamInlet(matches[0], max_buflen=10, max_chunklen=12)
        labels = _channel_labels(inlet.info(timeout=5))
        missing = [name for name in CHANNELS if name not in labels]
        if missing:
            inlet.close_stream()
            raise RuntimeError(f"EEG stream has no channel {', '.join(missing)}")
        self._rows = [labels.index(name) for name in CHANNELS]
        self._inlet = inlet
        self.clock = lsl.local_clock
        self.name = matches[0].source_id()

    def read(self, timeout_s: float) -> SampleChunk | None:
        if self._inlet is None:
            raise RuntimeError("source is not started")
        values, stamps = self._inlet.pull_chunk(timeout=timeout_s, max_samples=256)
        if not stamps:
            return None
        samples = np.asarray(values, dtype=np.float64)[:, self._rows].T
        return SampleChunk(np.asarray(stamps, dtype=np.float64), samples)

    def stop(self) -> None:
        inlet, self._inlet = self._inlet, None
        if inlet is not None:
            inlet.close_stream()
