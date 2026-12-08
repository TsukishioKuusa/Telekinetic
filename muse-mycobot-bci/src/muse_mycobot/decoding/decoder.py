from muse_mycobot.decoding.signal import relative_alpha_power
from muse_mycobot.types import DecoderResult, EEGWindow, Intent, SignalQuality


class AlphaDecoder:
    def __init__(self, score_threshold: float = 0.35):
        if not 0 <= score_threshold <= 1:
            raise ValueError("score_threshold must be between 0 and 1")
        self.score_threshold = score_threshold

    def decode(self, window: EEGWindow) -> DecoderResult:
        score, quality = relative_alpha_power(window)
        intent = (
            Intent.REQUEST_DEMO_POSE
            if quality == SignalQuality.VALID and score >= self.score_threshold
            else Intent.NO_COMMAND
        )
        return DecoderResult(intent, score, quality, window.end_time_s)
