import numpy as np
from synthetic import T0, chunks, make_stream

from muse_mycobot.decoding.clench import ClenchDetector


def detect(times, samples, **options):
    detector = ClenchDetector(**options)
    return [t - T0 for chunk in chunks(times, samples) for t in detector.push(chunk)]


def test_each_clench_is_detected_once_and_quickly():
    onsets = detect(*make_stream(12, clench=(4.0, 7.0, 10.0)))
    assert len(onsets) == 3
    for onset, start in zip(onsets, (4.0, 7.0, 10.0)):
        assert start < onset < start + 0.4


def test_noise_and_alpha_alone_do_not_count_as_clenches():
    assert detect(*make_stream(30, alpha=((5, 15),), seed=3)) == []


def test_missing_samples_are_skipped_and_do_not_break_the_baseline():
    times, samples = make_stream(12, clench=(8.0,))
    samples[:, 1000:1100] = np.nan
    assert len(detect(times, samples)) == 1


def test_mains_hum_is_ignored():
    times, samples = make_stream(10)
    samples += 200 * np.sin(2 * np.pi * 50 * (times - T0))
    samples[:, 1500:] += 200 * np.sin(2 * np.pi * 100 * (times[1500:] - T0))
    assert detect(times, samples) == []
