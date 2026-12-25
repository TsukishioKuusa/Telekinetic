"""Combos for key 2: a short string of blinks and jaw clenches picks the command.

After key 1 (eyes closed) the wearer gives gestures, read in order:

* ``B2``, ``B3``...: quick blinks, at most ``blink_gap_s`` apart, counted as one group;
* ``C``: a jaw clench shorter than ``hold_s``;
* ``H``: a jaw clench held for ``hold_s`` or longer.

A single blink is never a gesture: natural blinks come one at a time, so
``B1`` groups are left out. A combo is the gestures joined by spaces, e.g.
``"B2 C"``. It ends once
``end_gap_s`` passes without a new gesture and no clench is still held. A
clench also moves the blink signal, so blinks from ``clench_guard_s[0]`` before
a clench starts to ``clench_guard_s[1]`` after it ends are dropped. The tracker
only collects and reads gestures; ``TwoKeyGate`` decides what the combo does.
"""

from dataclasses import dataclass, field


@dataclass
class ComboTracker:
    blink_gap_s: float = 0.6
    hold_s: float = 1.2
    end_gap_s: float = 1.0
    clench_guard_s: tuple[float, float] = (0.35, 0.7)
    start_s: float = 0.0
    blinks: list[float] = field(default_factory=list)
    clenches: list[list[float | None]] = field(default_factory=list)  # [onset, end]

    def start(self, now: float) -> None:
        self.start_s = now
        self.blinks = []
        self.clenches = []

    def add_blink(self, t: float) -> None:
        if t > self.start_s:
            self.blinks.append(t)

    def add_clench(self, onset: float) -> None:
        if onset > self.start_s:
            self.clenches.append([onset, None])

    def end_clench(self, t: float) -> None:
        for clench in self.clenches:
            if clench[1] is None and t >= clench[0]:
                clench[1] = t

    @property
    def holding(self) -> bool:
        return any(end is None for _, end in self.clenches)

    @property
    def started(self) -> bool:
        return bool(self.so_far())

    def _real_blinks(self) -> list[float]:
        before, after = self.clench_guard_s
        return [t for t in self.blinks if not any(
            onset - before <= t <= (end if end is not None else float("inf")) + after
            for onset, end in self.clenches)]

    def _gestures(self) -> list[tuple[float, float, str]]:
        """(start, end, kind) in time order; blinks still single, kind 'B'."""
        items = [(t, t, "B") for t in self._real_blinks()]
        for onset, end in self.clenches:
            kind = "H" if end is not None and end - onset >= self.hold_s else "C"
            items.append((onset, end if end is not None else onset, kind))
        return sorted(items)

    def so_far(self) -> str:
        tokens: list[str] = []
        last_blink: float | None = None
        count = 0
        for start, _, kind in self._gestures():
            if kind == "B" and last_blink is not None and start - last_blink <= self.blink_gap_s:
                count += 1
                tokens[-1] = f"B{count}"
            elif kind == "B":
                count = 1
                tokens.append("B1")
            else:
                tokens.append(kind)
            last_blink = start if kind == "B" else None
        return " ".join(token for token in tokens if token != "B1")

    def finished(self, now: float) -> str | None:
        """The combo once it is complete, else None."""
        gestures = self._gestures()
        if not self.so_far() or self.holding:
            return None
        last_end = max(end for _, end, _ in gestures)
        if now - last_end < self.end_gap_s:
            return None
        return self.so_far()
