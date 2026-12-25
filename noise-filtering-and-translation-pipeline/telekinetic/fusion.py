"""The dialogue: guess an action from the EEG, ask the wearer, act only after a confirmation.

    LISTEN --(one task clearly wins)--> ASK "turn left?" --(jaw clench)--> command
       ^                                   |
       +---- no answer in time, or the head moves

Modes follow the study conditions:
  none   (A) no question: the guess is executed at once
  neural (B) thinking the same thing again confirms
  jaw    (C) a jaw clench confirms
"""
from collections import deque

import numpy as np

MODES = {"A": "none", "B": "neural", "C": "jaw"}


class Dialogue:
    """Every method returns a list of events: dicts with kind, t and label.

    kind is ask, command, timeout or cancel. Class 0 (rest) never leads to a question.
    """

    def __init__(self, cfg, labels, mode="jaw"):
        if mode not in MODES.values():
            raise ValueError(f"unknown confirmation mode: {mode}")
        self.cfg, self.labels, self.mode = cfg, labels, mode
        self.recent = deque(maxlen=cfg["average_windows"])
        self.quiet_until = float("-inf")
        self.pending = None  # (class index, time of the question, confidence)

    @property
    def average(self):
        return np.mean(self.recent, axis=0) if self.recent else None

    def _event(self, kind, t, index, confidence):
        return dict(kind=kind, t=float(t), label=self.labels[index], confidence=round(float(confidence), 3))

    def _close(self, kind, t):
        index, _, confidence = self.pending
        self.pending = None
        self.recent.clear()
        self.quiet_until = t + self.cfg["cooldown_s"]
        return [self._event(kind, t, index, confidence)]

    def tick(self, t):
        """Call regularly: closes a question that was not answered."""
        if self.pending and t - self.pending[1] > self.cfg["confirm_timeout_s"]:
            return self._close("timeout", t)
        return []

    def cancel(self, t):
        """The signal became unusable (head movement, loose electrode, lost stream)."""
        self.recent.clear()
        return self._close("cancel", t) if self.pending else []

    def neural(self, probs, t):
        """Feed the class probabilities of one accepted EEG window."""
        events = self.tick(t)
        if t < self.quiet_until or (self.pending and self.mode == "jaw"):
            return events
        self.recent.append(np.asarray(probs, float))
        if len(self.recent) < self.recent.maxlen:
            return events
        average = self.average
        best = int(average.argmax())
        if best == 0 or average[best] < self.cfg["ask_threshold"]:
            return events
        if self.pending:  # mode neural: windows after the question decide
            return events + (self._close("command", t) if best == self.pending[0] else [])
        self.pending = (best, t, average[best])
        if self.mode == "none":
            return events + self._close("command", t)
        self.recent.clear()
        return events + [self._event("ask", t, best, average[best])]

    def jaw(self, t):
        """Feed one jaw-clench onset."""
        events = self.tick(t)
        if self.mode != "jaw" or not self.pending or t - self.pending[1] < self.cfg["min_answer_s"]:
            return events  # a clench faster than any reaction was not an answer
        return events + self._close("command", t)
