"""Deterministic safety gates: jaw clench (EMG) and head motion (IMU). No ML here."""
import numpy as np

from . import FS, IMU_FS, TEMPORAL
from .dsp import StreamFilter, design


class JawGate:
    """20-100 Hz RMS at TP9/TP10 against an adaptive z-score baseline."""

    def __init__(self, cfg, line_hz=50.0):
        self.cfg = cfg
        self.filter = StreamFilter(design(cfg["band_hz"], line_hz), 2)
        self.reset()

    def reset(self):
        self.filter.reset()
        self.buffer = np.full((self.cfg["rms_samples"], 2), np.nan)
        self.count = 0
        self.mean = self.var = None
        self.high = 0
        self.warm = 0
        self.z = 0.0
        self.last_high_t = -np.inf
        self.trace = []  # (time, min RMS of both sides), used by calibration

    def push(self, eeg, t, moving=lambda t: False):
        """Return the onset times of confirmed clenches in this chunk.

        moving(t) tells whether the head moves; the baseline must not learn from that.
        """
        onsets = []
        y = self.filter.push(np.asarray(eeg)[:, TEMPORAL])
        hop, start = self.cfg["hop_samples"], 0
        while start < len(y):
            stop = min(len(y), start + hop - self.count % hop)
            self.buffer = np.concatenate((self.buffer, y[start:stop]))[-self.cfg["rms_samples"]:]
            self.count += stop - start
            if self.count % hop == 0 and self._hop(t[stop - 1], moving(t[stop - 1])):
                onsets.append(float(t[stop - 1]))
            start = stop
        return onsets

    def _hop(self, t, moving):
        cfg = self.cfg
        if np.isnan(self.buffer).any():
            self.high = 0
            return False
        rms = np.sqrt(np.mean(self.buffer ** 2, axis=0))
        self.trace.append((float(t), float(rms.min())))
        if len(self.trace) > 100_000:
            del self.trace[:50_000]
        if self.mean is None:
            if moving:
                return False
            self.mean, self.var = rms.copy(), (0.2 * rms) ** 2
        sigma = np.maximum(np.sqrt(self.var), np.maximum(0.1 * self.mean, 0.5))
        # Both sides must rise: one loose electrode alone cannot confirm.
        self.z = float(((rms - self.mean) / sigma).min())
        over = self.z > cfg["z_threshold"] and rms.min() > cfg["rms_min_uv"]
        hop_s = cfg["hop_samples"] / FS
        self.high = self.high + 1 if over else 0
        too_long = self.high * hop_s > cfg["max_clench_s"]
        if over and not too_long:
            self.last_high_t = float(t)
        elif not moving:
            self.warm += 1
            # Learn faster during the first seconds, then track slow drift.
            rate = max(hop_s / cfg["baseline_tau_s"], 1 / (self.warm + 1))
            delta = rms - self.mean
            if too_long:
                rate = 0.1
            else:  # one outlier must not inflate the baseline
                delta = np.clip(delta, -3 * sigma, 3 * sigma)
            self.mean = self.mean + rate * delta
            self.var = (1 - rate) * (self.var + rate * delta ** 2)
        return self.high == cfg["sustain_hops"]


class MotionGate:
    """||a-g||, ||w|| and jerk thresholds on accelerometer (g) and gyroscope (deg/s)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.g = self.last_acc = None
        self.last_t = self.last_motion_t = -np.inf
        self.bias = np.asarray(self.cfg.get("gyro_bias", (0.0, 0.0, 0.0)), float)
        self.recent = np.empty((0, 3))
        self.level = 0.0  # 1.0 = threshold
        self.trace = []   # (time, acc, gyro, jerk) averaged over the window

    def push(self, imu, t):
        """imu: (n, 6) = acc xyz [g], gyro xyz [deg/s]."""
        cfg = self.cfg
        keep = max(1, round(cfg["window_s"] * IMU_FS))
        for row, stamp in zip(np.asarray(imu, float), t):
            if not np.isfinite(row).all():
                continue
            acc, gyro = row[:3], row[3:]
            if self.g is None or stamp - self.last_t > 1:
                self.g, self.last_acc = acc.copy(), acc
                self.recent = np.empty((0, 3))
            rate = 1 / IMU_FS / cfg["gravity_tau_s"]
            jerk = np.linalg.norm(acc - self.last_acc) * IMU_FS
            values = (np.linalg.norm(acc - self.g), np.linalg.norm(gyro - self.bias), jerk)
            self.g += rate * (acc - self.g)
            self.last_acc, self.last_t = acc, float(stamp)
            self.recent = np.vstack((self.recent, values))[-keep:]
            # RMS over 200 ms: one noisy IMU sample is not a head movement.
            level = np.sqrt((self.recent ** 2).mean(axis=0))
            self.trace.append((float(stamp), *level))
            if len(self.trace) > 100_000:
                del self.trace[:50_000]
            limits = (cfg["acc_threshold_g"], cfg["gyro_threshold_dps"], cfg["jerk_threshold_gps"])
            self.level = float((level / limits).max())
            if self.level > 1:
                self.last_motion_t = float(stamp)

    def veto(self, t):
        """Why EEG ending at time t must be rejected, or None."""
        if t - self.last_t > self.cfg["stale_s"]:
            return "no_imu"
        if t - self.last_motion_t < self.cfg["hold_s"]:
            return "head_motion"
        return None
