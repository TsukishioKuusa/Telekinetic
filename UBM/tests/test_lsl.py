"""Bluetooth decoding helpers and the real LSL path, with a fake headband."""
import json
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from telekinetic import FS, ROOT, load_config
from telekinetic.arm import PrintArm
from telekinetic.live import LslOutput, run_live
from telekinetic.muse_stream import _load_muse, imu_chunk
from telekinetic.pipeline import Pipeline

pylsl = pytest.importorskip("pylsl")


def test_imu_packet_is_transposed_and_spread_in_time():
    muse = _load_muse()("x", callback_eeg=lambda *a: None)
    ints = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # x0 y0 z0 x1 y1 z1 x2 y2 z2
    packet = b"\x00\x07" + b"".join(i.to_bytes(2, "big", signed=True) for i in ints)
    _, samples = muse._unpack_imu_channel(packet)
    rows, t = imu_chunk(samples, [10.0] * 3)
    np.testing.assert_array_equal(rows, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    np.testing.assert_allclose(t, [10 - 2 / 52, 10 - 1 / 52, 10])


def test_live_loop_over_lsl(tmp_path, monkeypatch):
    from muselsl.lsl_outlet import build_outlet
    from muselsl.muse import Muse
    from telekinetic import live, sources
    monkeypatch.setattr(live, "ROOT", tmp_path)
    descriptors = Muse("test", callback_eeg=lambda *a: None).stream_descriptors()
    outlets = {d.name: build_outlet(d, "-pytest") for d in descriptors if d.name != "PPG"}
    stop = threading.Event()

    def headband():
        n, start, rng = 0, pylsl.local_clock(), np.random.default_rng(0)
        while not stop.is_set():
            time.sleep(12 / FS)
            while start + (n + 12) / FS < pylsl.local_clock():
                t = start + np.arange(n, n + 12) / FS
                x = 20 * np.sin(2 * np.pi * 10 * t) + 40 * np.sin(2 * np.pi * 50 * t)
                x = np.repeat(x[:, None], 5, 1) + rng.normal(0, 3, (12, 5))
                outlets["EEG"].push_chunk(x.tolist(), t.tolist())
                imu_t = [t[0], t[-1]]
                outlets["ACC"].push_chunk([[0.0, 0.0, 1.0]] * 2, imu_t)
                outlets["GYRO"].push_chunk([[0.0, 0.0, 0.0]] * 2, imu_t)
                n += 12

    thread = threading.Thread(target=headband, daemon=True)
    thread.start()
    # Only look at the fake headband, even if a real one is streaming.
    monkeypatch.setattr(sources.LslSource, "_find", lambda self, timeout: {
        s.type(): s for s in pylsl.resolve_byprop("source_id", "Muse-pytest", minimum=3, timeout=5)})
    source = sources.LslSource(spawn=False, wait_s=10)
    try:
        result = run_live(source, Pipeline(load_config()), PrintArm({}), duration=5, sound=False)
    finally:
        source.close()
        stop.set()
        thread.join(2)
    assert result["status"].get("ok", 0) >= 5, result["status"]
    table = np.genfromtxt(result["stem"] + "_clean.csv", delimiter=",", skip_header=1)
    clean = table[np.isfinite(table).all(axis=1)]
    assert len(clean) > 2 * FS
    f = np.abs(np.fft.rfft(clean[-2 * FS:, 1] * np.hanning(2 * FS)))
    assert f[20] > 100 * f[100]  # 10 Hz kept, 50 Hz removed
    assert np.allclose(np.diff(clean[-FS:, 0]), 1 / FS, atol=2e-3)


def test_published_streams():
    from telekinetic.pipeline import Output
    out = LslOutput()
    clean = pylsl.StreamInlet(pylsl.resolve_byprop("name", "Telekinetic-Clean", timeout=5)[0])
    command = pylsl.StreamInlet(pylsl.resolve_byprop("name", "Telekinetic-Command", timeout=5)[0])
    clean.open_stream(5)
    command.open_stream(5)
    time.sleep(0.2)
    t = pylsl.local_clock()
    out.push(Output(np.ones((3, 4)), t + np.arange(3) / FS, events=[dict(kind="command", t=t, label="left")]), dict(left="GO"))
    assert json.loads(command.pull_sample(5)[0][0]) == dict(kind="command", t=t, label="left", command="GO")
    assert clean.pull_sample(5)[0] == [1, 1, 1, 1]


def test_streamer_child_starts_and_stops_with_its_parent():
    """Regression: reading stdin in a thread froze every import on Windows."""
    child = subprocess.Popen([sys.executable, "-u", "-m", "telekinetic", "stream", "--child",
                              "--name", "Muse-does-not-exist"], cwd=ROOT, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = []
    reader = threading.Thread(target=lambda: lines.extend(child.stdout), daemon=True)
    reader.start()
    try:
        end = time.monotonic() + 30
        while not any("Bluetooth" in x.decode("utf-8", "replace") for x in lines):
            assert time.monotonic() < end and child.poll() is None, lines
            time.sleep(0.1)
        child.stdin.close()
        child.wait(20)
        reader.join(2)
    finally:
        child.kill()
    print(b"".join(lines).decode("utf-8", "replace"))
