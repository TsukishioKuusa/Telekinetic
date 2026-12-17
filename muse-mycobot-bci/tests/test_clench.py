from muse_mycobot.acquisition.live import RandomEEGSource, SecondPlan
from muse_mycobot.decoding.clench import JawClenchDetector


def detect(source, seconds, chunk_size=16, rate=256):
    detector = JawClenchDetector()
    onsets = []
    for first in range(0, seconds * rate, chunk_size):
        onsets += detector.push(source.make_chunk(first, chunk_size))
    return onsets


def scripted_source(plans, seed=0):
    source = RandomEEGSource(spontaneous_clench_probability=0, alpha_probability=0, seed=seed)
    source.plan = list(plans)
    return source


def test_each_clench_is_detected_once_and_promptly():
    idle = SecondPlan(False, None, "idle")
    plans = [idle] * 3 + [SecondPlan(False, 0.3, "clench"), idle, SecondPlan(True, 0.2, "clench")]
    plans += [idle] * 2
    onsets = detect(scripted_source(plans), len(plans))
    assert len(onsets) == 2
    for onset, start in zip(onsets, (3.3, 5.2)):
        assert 0 < onset - start < 0.35  # detected within ~a third of a second


def test_alpha_and_noise_do_not_trigger():
    for seed in range(5):
        source = RandomEEGSource(alpha_probability=0.5, spontaneous_clench_probability=0,
                                 seed=seed)
        assert detect(source, 20) == []


def test_no_detection_during_warmup():
    plans = [SecondPlan(False, 0.3, "clench")] + [SecondPlan(False, None, "idle")] * 2
    assert detect(scripted_source(plans), 3) == []
