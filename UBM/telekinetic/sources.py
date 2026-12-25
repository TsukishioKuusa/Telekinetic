"""Where samples come from: the headband (LSL) or a recording played at normal speed.

poll() returns (eeg, eeg_t, imu, imu_t), or None when a recording has ended.
"""
import subprocess
import sys
import time

import numpy as np

from . import CHANNELS, ROOT


class ReplaySource:
    def __init__(self, rec, speed=1.0):
        self.rec, self.speed = rec, speed
        self.i = self.j = 0
        self.began = time.monotonic()
        self.origin = rec["eeg_t"][0]

    def clock(self):
        return self.origin + (time.monotonic() - self.began) * self.speed

    def poll(self, timeout=0.05):
        rec = self.rec
        if self.i >= len(rec["eeg_t"]):
            return None
        time.sleep(timeout / max(self.speed, 1))
        now = self.clock()
        i, j = np.searchsorted(rec["eeg_t"], now), np.searchsorted(rec["imu_t"], now)
        out = (rec["eeg"][self.i:i], rec["eeg_t"][self.i:i], rec["imu"][self.j:j], rec["imu_t"][self.j:j])
        self.i, self.j = max(i, self.i), max(j, self.j)
        return out

    def answer(self, t):
        """Simulated wearer: clench the jaw 0.8 s after a question."""
        from .simulate import add_clench
        add_clench(self.rec, max(t + 0.8, self.clock()))

    def close(self):
        pass


class LslSource:
    """Use running Muse LSL streams, or start the Bluetooth streamer if there are none."""

    def __init__(self, name=None, wait_s=90, spawn=True):
        import pylsl
        self.pylsl, self.child = pylsl, None
        try:
            streams = self._find(2)
            if not streams and spawn:
                command = [sys.executable, "-u", "-m", "telekinetic", "stream", "--child"]
                self.child = subprocess.Popen(command + (["--name", name] if name else []),
                                              cwd=ROOT, stdin=subprocess.PIPE)
            end = time.monotonic() + wait_s
            while not streams and time.monotonic() < end:
                if self.child and self.child.poll() is not None:
                    raise RuntimeError("Không khởi động được luồng Muse (xem thông báo ở trên).")
                streams = self._find(1)
            if not streams:
                raise RuntimeError("Không nhận được luồng Muse.")
            missing = {"ACC", "GYRO"} - set(streams)
            if missing:
                raise RuntimeError("Có luồng EEG nhưng thiếu " + ", ".join(sorted(missing)) +
                                   ". Đóng cửa sổ MuseLSL.cmd rồi chạy lại để pipeline tự kết nối.")
            self.inlets = {k: pylsl.StreamInlet(s, max_buflen=30, processing_flags=pylsl.proc_clocksync)
                           for k, s in streams.items()}
            self.order = self._channels(self.inlets["EEG"])
            for inlet in self.inlets.values():
                inlet.open_stream(timeout=10)
        except BaseException:
            self.close()
            raise
        self.gyro = np.empty((0, 4))
        self.waiting = np.empty((0, 4))

    def _find(self, timeout):
        found = self.pylsl.resolve_byprop("type", "EEG", timeout=timeout)
        ids = sorted({s.source_id() for s in found if s.name() == "Muse"})
        if len(ids) > 1:
            raise RuntimeError("Có nhiều luồng Muse đang chạy: " + ", ".join(ids) + ". Chỉ để lại một.")
        if not ids:
            return {}
        streams = {s.type(): s for s in self.pylsl.resolve_byprop("source_id", ids[0], minimum=3, timeout=2)}
        return {k: streams[k] for k in ("EEG", "ACC", "GYRO") if k in streams}

    @staticmethod
    def _channels(inlet):
        info = inlet.info(timeout=10)
        node, labels = info.desc().child("channels").first_child(), []
        for _ in range(info.channel_count()):
            labels.append(node.child_value("label"))
            node = node.next_sibling()
        return [labels.index(c) for c in CHANNELS]

    def clock(self):
        return self.pylsl.local_clock()

    @staticmethod
    def _pull(inlet, timeout=0.0):
        rows, t = inlet.pull_chunk(timeout=timeout, max_samples=1024)
        return np.asarray(rows, float), np.asarray(t, float)

    def poll(self, timeout=0.05):
        # max_samples is large, so pull_chunk always waits the full timeout: 20 polls per second.
        eeg, eeg_t = self._pull(self.inlets["EEG"], timeout)
        for key in ("ACC", "GYRO"):
            rows, t = self._pull(self.inlets[key])
            if len(t):
                rows = np.column_stack((t, rows[:, :3]))
                if key == "GYRO":
                    self.gyro = np.vstack((self.gyro, rows))[-104:]
                else:
                    self.waiting = np.vstack((self.waiting, rows))
        imu, imu_t = self._pair()
        eeg = eeg[:, self.order] if len(eeg_t) else np.empty((0, 4))
        return eeg, eeg_t, imu, imu_t

    def _pair(self):
        """Join each accelerometer sample with the nearest gyroscope sample (max 100 ms apart)."""
        acc = self.waiting
        self.waiting = np.empty((0, 4))
        if not len(acc) or not len(self.gyro):
            return np.empty((0, 6)), np.empty(0)
        distance = np.abs(acc[:, :1] - self.gyro[:, 0])
        nearest = distance.argmin(axis=1)
        ok = distance.min(axis=1) < 0.1
        return np.hstack((acc[:, 1:], self.gyro[nearest, 1:]))[ok], acc[ok, 0]

    def close(self):
        for inlet in getattr(self, "inlets", {}).values():
            inlet.close_stream()
        if self.child:
            try:
                self.child.stdin.close()
                self.child.wait(10)
            except (OSError, subprocess.TimeoutExpired):
                self.child.kill()
            self.child = None
