import numpy as np

from muse_mycobot.acquisition.live import RandomEEGSource, SampleChunk, WindowAssembler
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.decoding.signal import validate_window
from muse_mycobot.types import Intent, SignalQuality


def stream(source, seconds, chunk_size=16, rate=256):
    for first in range(0, seconds * rate, chunk_size):
        yield source.make_chunk(first, chunk_size)


def test_assembler_emits_valid_one_second_windows():
    source = RandomEEGSource(seed=1)
    assembler = WindowAssembler()
    windows = [w for chunk in stream(source, 3) for w in assembler.push(chunk)]
    # The third second is still open: no later sample has closed it yet.
    assert [w.start_time_s for w in windows] == [0.0, 1.0]
    assert all(validate_window(w) == SignalQuality.VALID for w in windows)


def test_alpha_seconds_decode_as_requests():
    decoder = AlphaDecoder(0.35)
    for probability, expected in ((1.0, Intent.REQUEST_DEMO_POSE), (0.0, None)):
        source = RandomEEGSource(alpha_probability=probability,
                                 spontaneous_clench_probability=0, seed=2)
        assembler = WindowAssembler()
        windows = [w for chunk in stream(source, 6) for w in assembler.push(chunk)]
        intents = [decoder.decode(w).intent for w in windows]
        if expected:
            assert set(intents) == {expected}
        else:
            # Pure noise mostly stays idle; a rare noise trigger is a false positive.
            assert intents.count(Intent.NO_COMMAND) >= len(intents) - 1


def test_assembler_splits_a_chunk_that_crosses_a_second():
    assembler = WindowAssembler(sample_rate_hz=4, channels=("A",))
    times = np.array([0.5, 0.75, 1.0, 1.25])
    done = assembler.push(SampleChunk(times, np.arange(4.0).reshape(1, 4)))
    assert len(done) == 1
    assert done[0].sample_times_s.tolist() == [0.5, 0.75]


def test_threaded_source_delivers_data_in_real_time():
    source = RandomEEGSource(seed=3)
    source.start()
    try:
        chunk = source.read(timeout_s=1.0)
    finally:
        source.stop()
    assert chunk is not None
    assert chunk.samples_uv.shape == (4, 16)
