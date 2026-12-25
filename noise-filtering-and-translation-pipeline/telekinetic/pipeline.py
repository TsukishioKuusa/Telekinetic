"""The real-time pipeline: raw Muse chunks in, questions and confirmed commands out."""
from dataclasses import dataclass, field

import numpy as np

from . import FS, IMU_FS, WINDOW
from .dsp import StreamFilter, design, fill_short_gaps, raw_problem
from .decoders import labels_of
from .fusion import Dialogue
from .gates import JawGate, MotionGate


@dataclass
class Decision:
    """One line of output, every hop_samples samples (0.25 s)."""
    t: float
    status: str            # ok, or why the EEG window was rejected
    probs: list | None     # one probability per class; None when rejected
    jaw_z: float
    motion: float          # 1.0 = threshold
    pending: str | None    # the task the wearer is being asked about


@dataclass
class Output:
    clean: np.ndarray                              # (n, 4) uV, NaN where unusable
    t: np.ndarray
    decisions: list = field(default_factory=list)
    jaw_onsets: list = field(default_factory=list)
    events: list = field(default_factory=list)     # see fusion.Dialogue

    @property
    def commands(self):
        return [e for e in self.events if e["kind"] == "command"]


class Pipeline:
    """decoder.predict(data) gives class probabilities for the labels in config["tasks"].

    gated=False switches off the artifact gates (IMU, jaw, contact); only used as a baseline.
    """

    def __init__(self, config, decoder=None, mode="jaw", gated=True):
        self.cfg, self.decoder, self.gated = config, decoder, gated
        self.labels = labels_of(config)
        eeg = config["eeg"]
        self.hop = eeg["hop_samples"]
        self.filter = StreamFilter(design(eeg["band_hz"], eeg["line_hz"]), 4)
        self.jaw = JawGate(config["jaw"], eeg["line_hz"])
        self.motion = MotionGate(config["motion"])
        self.dialogue = Dialogue(config["dialogue"], self.labels, mode)
        self.reset()

    def reset(self):
        """Forget all signal history, e.g. after the stream was lost. Returns cancel events."""
        events = self.dialogue.cancel(getattr(self, "last_t", None) or 0.0)
        self.filter.reset()
        self.jaw.reset()
        self.motion.reset()
        self.raw = np.full((WINDOW, 4), np.nan)
        self.clean = np.full((WINDOW, 4), np.nan)
        self.imu = np.full((IMU_FS, 6), np.nan)
        self.last_t = None
        self.count = 0
        return events

    def push_imu(self, imu, t):
        """imu: (n, 6) accelerometer [g] and gyroscope [deg/s]. Push it before the EEG."""
        self.motion.push(imu, t)
        self.imu = np.vstack((self.imu, imu))[-IMU_FS:]

    def push_eeg(self, eeg, t):
        """eeg: (n, 4) raw microvolts in TP9, AF7, AF8, TP10 order; t: seconds."""
        eeg, t = np.asarray(eeg, float), np.asarray(t, float)
        if eeg.ndim != 2 or eeg.shape[1] != 4 or len(eeg) != len(t):
            raise ValueError("expected eeg (n, 4) and one timestamp per sample")
        out = Output(np.empty((0, 4)), np.empty(0))
        if not len(t):
            return out
        if self.last_t is not None:
            missing = round((t[0] - self.last_t) * FS) - 1
            if missing < -FS or missing > 5 * FS:
                out.events += self.reset()
            elif missing > 0:
                stamps = self.last_t + np.arange(1, missing + 1) / FS
                eeg = np.vstack((np.full((missing, 4), np.nan), eeg))
                t = np.concatenate((stamps, t))
        self.last_t = t[-1]
        out.t = t
        parts = []
        start = 0
        while start < len(t):  # cut at decision boundaries: output is chunk-size independent
            stop = min(len(t), start + self.hop - self.count % self.hop)
            parts.append(self._step(eeg[start:stop], t[start:stop], out))
            start = stop
        out.clean = np.vstack(parts)
        return out

    def _step(self, eeg, t, out):
        clean = self.filter.push(eeg)
        self.raw = np.vstack((self.raw, eeg))[-WINDOW:]
        self.clean = np.vstack((self.clean, clean))[-WINDOW:]
        self.count += len(t)
        for onset in self.jaw.push(eeg, t, self._moving):
            if self.gated and self.motion.veto(onset):
                continue
            out.jaw_onsets.append(onset)
            out.events += self.dialogue.jaw(onset)
        if self.count % self.hop == 0:
            self._decide(float(t[-1]), out)
        return clean

    def _moving(self, t):
        return self.gated and self.motion.veto(t) == "head_motion"

    def _decide(self, t, out):
        status, window = self.check(t)
        probs = None
        out.events += self.dialogue.tick(t)
        if status == "ok" and self.decoder is not None:
            data = dict(X_eeg=window.T[None], X_raw=self.raw_window().T[None], X_imu=self.imu.T[None])
            probs = self.decoder.predict(data)[0]
            out.events += self.dialogue.neural(probs, t)
            probs = [round(float(p), 3) for p in probs]
        elif status not in ("ok", "jaw"):
            # Muscle activity only pauses the decoder: it may be the answer to a question.
            out.events += self.dialogue.cancel(t)
        pending = self.dialogue.pending
        out.decisions.append(Decision(t, status, probs, self.jaw.z, self.motion.level,
                                      self.labels[pending[0]] if pending else None))

    def raw_window(self):
        filled = fill_short_gaps(self.raw)
        return filled if filled is not None else np.nan_to_num(self.raw)

    def check(self, t):
        """Gate the current window: (status, clean window or None)."""
        window = fill_short_gaps(self.clean)
        if self.gated:
            veto = self.motion.veto(t)
            if veto:
                return veto, None
            if t - self.jaw.last_high_t < WINDOW / FS:
                return "jaw", None
            problem = raw_problem(self.raw)
            if problem:
                return problem, None
        return ("missing", None) if window is None else ("ok", window)


def run_recording(pipe, rec, chunk=12, trials=False):
    """Replay a recording through the pipeline as if it were live.

    trials=True drops thoughts and questions at every cue, like a live study session.
    """
    t, imu_t = rec["eeg_t"], rec["imu_t"]
    starts = [c[1] for c in rec["cues"]] if trials else []
    j = 0
    total = Output(np.empty((0, 4)), np.empty(0))
    clean, stamps = [], []
    for i in range(0, len(t), chunk):
        end = min(i + chunk, len(t))
        while starts and t[i] >= starts[0]:
            total.events += pipe.dialogue.cancel(starts.pop(0))
        k = np.searchsorted(imu_t, t[end - 1], side="right")
        if k > j:
            pipe.push_imu(rec["imu"][j:k], imu_t[j:k])
            j = k
        out = pipe.push_eeg(rec["eeg"][i:end], t[i:end])
        clean.append(out.clean)
        stamps.append(out.t)
        total.decisions += out.decisions
        total.jaw_onsets += out.jaw_onsets
        total.events += out.events
    if clean:
        total.clean, total.t = np.vstack(clean), np.concatenate(stamps)
    return total
