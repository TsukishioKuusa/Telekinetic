from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray


class Intent(StrEnum):
    NO_COMMAND = "NO_COMMAND"
    REQUEST_DEMO_POSE = "REQUEST_DEMO_POSE"


class SignalQuality(StrEnum):
    VALID = "valid"
    MISSING = "missing"
    NONFINITE = "nonfinite"
    FLAT = "flat"
    DISCONTINUOUS = "discontinuous"


@dataclass(frozen=True)
class EEGWindow:
    channel_names: tuple[str, ...]
    samples_uv: NDArray[np.float64]
    sample_rate_hz: float
    sample_times_s: NDArray[np.float64]
    start_time_s: float
    end_time_s: float


@dataclass(frozen=True)
class DecoderResult:
    intent: Intent
    score: float
    signal_quality: SignalQuality
    window_timestamp_s: float
