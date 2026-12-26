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


def test_a_noisy_start_does_not_inflate_the_baseline():
    detector = ClenchDetector(warmup_s=1.0, hop_samples=32)
    warmup = [20.0] * 5 + [1.0] * 3  # the headband is still settling for most of it
    for power in warmup:
        detector._step(power)
    assert detector.baseline < 2.0


def test_light_tension_raises_the_baseline_slowly():
    detector = ClenchDetector(warmup_s=0.125, hop_samples=32)
    detector._step(1.0)
    for _ in range(80):  # ten seconds at 2.5x: tense, but not a clench
        detector._step(2.5)
    assert detector.baseline < 1.8


def test_a_held_clench_that_fades_is_not_cut_short():
    from muse_mycobot.decoding.clench import ClenchDetector
    detector = ClenchDetector(warmup_s=0.25)
    detector.baseline = 1.0
    detector._warmup = [1.0] * detector.warmup_hops
    powers = [1, 1, 20, 20, 5, 2.5, 4, 1.5, 3, 1, 1, 1, 1]  # burst, fading hold, release
    starts = []
    for i, power in enumerate(powers):
        detector._hop_time = i * 0.125
        starts.append(detector._step(power))
    assert starts.count(True) == 1
    assert detector.offsets == [9 * 0.125]  # the first of three quiet hops, not hop 5


def test_two_quick_clenches_without_a_full_release_count_twice():
    from muse_mycobot.decoding.clench import ClenchDetector
    detector = ClenchDetector(warmup_s=0.25)
    detector.baseline = 1.0
    detector._warmup = [1.0] * detector.warmup_hops
    powers = [1, 20, 20, 2.5, 2.5, 20, 20, 1, 1, 1, 1]  # dip below 3, but not 375 ms below 2
    starts = []
    for i, power in enumerate(powers):
        detector._hop_time = i * 0.125
        starts.append(detector._step(power))
    assert starts.count(True) == 2
    assert detector.offsets == [3 * 0.125, 7 * 0.125]  # first ends at its dip
