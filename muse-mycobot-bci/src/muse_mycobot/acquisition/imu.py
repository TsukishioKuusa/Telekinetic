"""Head tilt data: the ACC stream that muse-eeg/start_lsl.py publishes beside the EEG."""

import numpy as np


class IMUSource:
    """Reads acceleration (g; X, Y, Z) of the same headband as the EEG stream."""

    def __init__(self, resolve_timeout_s: float = 5.0, lsl=None):
        self.resolve_timeout_s = resolve_timeout_s
        self._lsl = lsl
        self._inlet = None

    def start(self, source_id: str, clock=None) -> None:
        lsl = self._lsl
        if lsl is None:
            import pylsl as lsl
        streams = lsl.resolve_bypred(f"type='ACC' and source_id='{source_id}'",
                                     timeout=self.resolve_timeout_s)
        if len(streams) != 1:
            raise RuntimeError(
                f"found {len(streams)} ACC streams for {source_id}: restart muse-eeg/start_lsl.py "
                "and wait for 'Streaming EEG + ACC + GYRO'")
        self._inlet = lsl.StreamInlet(streams[0], max_buflen=10)
        self._inlet.open_stream(timeout=self.resolve_timeout_s)

    def read(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Everything received since the last call: times (n,), acceleration (n, 3)."""
        values, stamps = self._inlet.pull_chunk(timeout=0.0, max_samples=512)
        if not stamps:
            return None
        return np.asarray(stamps, float), np.asarray(values, float)[:, :3]

    def show(self, steering, state: str) -> None:
        pass  # nothing to preview

    def stop(self) -> None:
        inlet, self._inlet = self._inlet, None
        if inlet is not None:
            inlet.close_stream()
