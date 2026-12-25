from types import SimpleNamespace

import numpy as np
import pytest
from synthetic import FS, T0, chunks, make_stream

from muse_mycobot.acquisition.stream import LSLSource, WindowAssembler
from muse_mycobot.decoding.signal import validate_window
from muse_mycobot.types import SignalQuality


def test_windows_are_one_second_valid_and_never_early():
    times, samples = make_stream(3.5)
    assembler = WindowAssembler()
    for chunk in chunks(times, samples):
        assembler.push(chunk)
    assert assembler.pop_ready(T0 + 1.5) and len(assembler.pop_ready(T0 + 1.5)) == 0
    windows = assembler.pop_ready(T0 + 10)
    assert [w.start_time_s - T0 for w in windows] == pytest.approx([1.0, 2.0])
    assert all(validate_window(w) == SignalQuality.VALID for w in windows)


def test_lost_samples_and_gaps_make_invalid_windows():
    times, samples = make_stream(3)
    samples[1, 300] = np.nan  # muse-eeg marks a lost channel packet as NaN
    times[600:] += 0.5  # an interruption: time stamps jump
    assembler = WindowAssembler()
    for chunk in chunks(times, samples):
        assembler.push(chunk)
    qualities = [validate_window(w) for w in assembler.pop_ready(T0 + 10)]
    assert qualities == [SignalQuality.VALID, SignalQuality.NONFINITE, SignalQuality.DISCONTINUOUS]


class FakeLSL:
    """Just enough of pylsl: streams with channel labels in Muse order plus AUX."""

    LABELS = ["TP9", "AF7", "AF8", "TP10", "Right AUX"]

    def __init__(self, streams):
        self.streams = streams
        self.closed = 0

    @staticmethod
    def stream(source_id="MuseAB", host="mac.local", rate=FS):
        return SimpleNamespace(source_id=lambda: source_id, hostname=lambda: host,
                               nominal_srate=lambda: rate)

    def resolve_byprop(self, prop, value, timeout):
        assert (prop, value) == ("type", "EEG")
        return self.streams

    def StreamInlet(self, info, **_):
        lsl = self

        class Channel:
            def __init__(self, i):
                self.i = i

            def child_value(self, _):
                return lsl.LABELS[self.i]

            def next_sibling(self):
                return Channel(self.i + 1)

        description = SimpleNamespace(child=lambda _: SimpleNamespace(
            first_child=lambda: Channel(0)))
        full = SimpleNamespace(desc=lambda: description, channel_count=lambda: 5)

        def pull_chunk(timeout, max_samples):
            return [[1, 2, 3, 4, 99], [5, 6, 7, 8, 99]], [T0, T0 + 1 / FS]

        def close_stream():
            lsl.closed += 1

        return SimpleNamespace(info=lambda timeout: full, pull_chunk=pull_chunk,
                               close_stream=close_stream)

    local_clock = staticmethod(lambda: T0)


def test_lsl_source_picks_the_local_muse_stream_and_orders_channels():
    lsl = FakeLSL([FakeLSL.stream(host="other-pc"), FakeLSL.stream(), FakeLSL.stream(rate=64)])
    source = LSLSource(lsl=lsl, hostname="mac")
    source.start()
    chunk = source.read(0.1)
    assert chunk.samples_uv.tolist() == [[1, 5], [2, 6], [3, 7], [4, 8]]
    assert source.clock() == T0
    source.stop()
    assert lsl.closed == 1


@pytest.mark.parametrize("streams, message", [
    ([], "start muse-eeg"),
    ([FakeLSL.stream("A"), FakeLSL.stream("B")], "--lsl-source"),
])
def test_lsl_source_needs_exactly_one_stream(streams, message):
    with pytest.raises(RuntimeError, match=message):
        LSLSource(lsl=FakeLSL(streams), hostname="mac").start()
