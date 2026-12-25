"""Interrupting and resuming the public benchmark, on random data (never the real recordings)."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from telekinetic import benchmark


def double(x):
    return 2 * x


def die(_):
    os._exit(4)


def fail(_):
    raise MemoryError("too big")


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    return tmp_path


def log(root):
    return (root / "logs" / "benchmark.log").read_text(encoding="utf-8")


def test_a_dead_worker_keeps_finished_parts(root):
    files = [root / f"{i}.json" for i in range(3)]
    assert benchmark.run_parts([(double, 1, files[0])], 1) == [2]
    with pytest.raises(RuntimeError):
        benchmark.run_parts([(double, 1, files[0]), (die, 0, files[1])], 1)
    assert "DỪNG" in log(root)
    # Resuming must not compute part 0 again: "fail" would raise if it were called.
    assert benchmark.run_parts([(fail, 1, files[0]), (double, 5, files[1])], 1) == [2, 10]


def test_an_error_is_logged_and_other_parts_continue(root):
    files = [root / f"{i}.json" for i in range(2)]
    with pytest.raises(RuntimeError):
        benchmark.run_parts([(fail, 0, files[0]), (double, 3, files[1])], 1)
    assert "MemoryError" in log(root) and "Traceback" in log(root)
    assert not files[0].exists() and json.loads(files[1].read_text())["result"] == 6


def test_a_half_written_part_is_computed_again(root):
    file = root / "0.json"
    file.write_text('{"result": 1')
    assert benchmark.run_parts([(double, 4, file)], 1) == [8]


def test_resumed_run_gives_the_same_report(root, monkeypatch):
    paths = [Path(f"muse_2024-06-{d:02d}--10-00-00_1.npz") for d in range(1, 6)]

    def windows(path):
        rng = np.random.default_rng(int(path.stem[13:15]))
        block = np.repeat(np.arange(6), 16)
        return dict(X_eeg=rng.normal(size=(96, 4, 256)), X_raw=rng.normal(size=(96, 4, 256)),
                    X_imu=rng.normal(size=(96, 6, 52)), y_label=block % 3, block=block, ok=np.ones(96, bool))

    monkeypatch.setattr(benchmark, "prepare", lambda workers: paths)
    monkeypatch.setattr(benchmark, "_windows", windows)
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", ThreadPoolExecutor)
    first = benchmark.run(1, networks=False)
    report = (root / "results" / "public_benchmark.json").read_text(encoding="utf-8")
    parts = sorted((root / "results" / "public_benchmark_parts").rglob("*.json"))
    assert len(parts) == 5 * 3 + 4 * 3
    for part in parts[::4]:
        part.unlink()
    assert benchmark.run(1, networks=False) == first
    assert (root / "results" / "public_benchmark.json").read_text(encoding="utf-8") == report
    assert f"còn {len(parts[::4])} phải tính" in log(root)
