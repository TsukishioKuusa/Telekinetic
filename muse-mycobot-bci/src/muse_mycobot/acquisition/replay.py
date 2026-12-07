import csv
import math
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from muse_mycobot.types import EEGWindow

CHANNELS = ("TP9", "AF7", "AF8", "TP10")
HEADERS = ("elapsed_s", *CHANNELS)


class ReplayError(ValueError):
    """Raised when a replay CSV cannot be interpreted safely."""


class ReplayTimeout(TimeoutError):
    """Raised when reading a replay exceeds its configured time limit."""


def read_windows(
    path: str | Path,
    sample_rate_hz: int = 256,
    timeout_s: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[EEGWindow]:
    if sample_rate_hz <= 0:
        raise ReplayError("sample_rate_hz must be positive")
    if timeout_s <= 0:
        raise ReplayError("timeout_s must be positive")

    started_at = clock()
    buckets: dict[int, list[tuple[float, list[float]]]] = {}
    previous_time: float | None = None
    try:
        stream = Path(path).open(newline="", encoding="utf-8")
    except OSError as exc:
        raise ReplayError(f"cannot open replay CSV: {exc}") from exc

    with stream:
        reader = csv.reader(stream)
        try:
            headers = tuple(next(reader))
        except StopIteration as exc:
            raise ReplayError("replay CSV is empty") from exc
        if headers != HEADERS:
            raise ReplayError(f"expected CSV headers: {','.join(HEADERS)}")

        for line_number, row in enumerate(reader, start=2):
            if clock() - started_at > timeout_s:
                raise ReplayTimeout(f"replay timed out at line {line_number}")
            if len(row) != len(HEADERS):
                raise ReplayError(f"line {line_number}: expected five columns")
            try:
                values = [float(value) for value in row]
            except ValueError as exc:
                raise ReplayError(f"line {line_number}: values must be numeric") from exc
            timestamp, *samples = values
            if not all(math.isfinite(value) for value in values):
                raise ReplayError(f"line {line_number}: values must be finite")
            if timestamp < 0:
                raise ReplayError(f"line {line_number}: elapsed_s cannot be negative")
            if previous_time is not None and timestamp <= previous_time:
                raise ReplayError(
                    f"line {line_number}: timestamps must be strictly increasing"
                )
            previous_time = timestamp
            buckets.setdefault(math.floor(timestamp), []).append((timestamp, samples))

    if not buckets:
        raise ReplayError("replay CSV contains no samples")

    for bucket_index in range(max(buckets) + 1):
        rows = buckets.get(bucket_index, [])
        times = np.asarray([item[0] for item in rows], dtype=np.float64)
        if rows:
            samples = np.asarray([item[1] for item in rows], dtype=np.float64).T
        else:
            samples = np.empty((len(CHANNELS), 0), dtype=np.float64)
        yield EEGWindow(
            channel_names=CHANNELS,
            samples_uv=samples,
            sample_rate_hz=float(sample_rate_hz),
            sample_times_s=times,
            start_time_s=float(bucket_index),
            end_time_s=float(bucket_index + 1),
        )
