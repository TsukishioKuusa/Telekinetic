"""Offline Universal Brain ablation. Synthetic data; a small fake encoder unless stated otherwise."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from telekinetic import ablation, load_config
from telekinetic import universal_brain as ub
from telekinetic.decoders import DECODERS, merge
from telekinetic.protocol import (TEXT, ablation_cues, alpha_cues, extract_windows, load_recording,
                                  save_recording, subset, volunteer_cues)
from telekinetic.simulate import make_recording
from telekinetic.training import calibrate_gates

CFG = load_config()
real = pytest.mark.skipif(importlib.util.find_spec("universal_brain") is None
                          or not (ub.WEIGHTS / "tiny" / "model.safetensors").exists(),
                          reason="needs universal-brain and the tiny weights")


def settings(**changes):
    config = copy.deepcopy(CFG)
    config["ubm"].update(dict(task="imagery", **changes) if "task" not in changes else changes)
    return config


def fake_loader(size, threads):
    """Channel-major tokens like the real encoder: log amplitude per patch, plus its place."""
    import torch

    def encoder(x, channel_positions):
        patches = x.unflatten(2, (-1, ub.PATCH))
        power = torch.log(patches.std(dim=3) + 1e-3)
        place = torch.arange(4.0)[None, :, None].expand_as(power)
        when = torch.arange(float(power.shape[2]))[None, None].expand_as(power)
        return torch.stack((power, power * (place == 0), power * (place == 3), place, when), -1).flatten(1, 2)
    return encoder


@pytest.fixture(scope="module")
def recording():
    return make_recording(ablation_cues(list(CFG["tasks"]), repetitions=2), seed=3)


@pytest.fixture(scope="module", params=("grow", "strict"))
def prepared(request, recording):
    config = settings(context=request.param)
    return config, ablation.windows([recording], config)[0]


def test_ubm_path_leaves_the_existing_preprocessing_unchanged(recording):
    config = merge(CFG, calibrate_gates(recording, CFG)[0])
    before, raw = extract_windows(recording, config, 2), recording["eeg"].copy()
    ub.prepare_signal(recording["eeg"])
    after = extract_windows(recording, config, 2)
    with_idle = extract_windows(recording, config, 2, ablation.IDLE)
    assert np.array_equal(raw, recording["eeg"], equal_nan=True)
    cued = np.isin(with_idle["block"], np.unique(before["block"]))
    for key in before:
        assert np.array_equal(before[key], after[key]), key
        assert np.array_equal(before[key], with_idle[key][cued]), key


def test_live_use_cannot_select_universal_brain():
    assert not set(ablation.HEADS) & set(DECODERS)
    package = Path(ablation.__file__).parent
    for name in ("live", "pipeline", "gates", "fusion", "arm", "decoders", "sources"):
        source = (package / f"{name}.py").read_text(encoding="utf-8")
        assert "ablation" not in source and "universal_brain" not in source, name


def test_context_stays_inside_the_cue(prepared):
    config, data = prepared
    start = data["timestamps"] - data["patches"] * 0.5
    assert (start >= data["cue_t"] + 1 - 1 / 128).all()
    assert set(data["activity"]) == ({"rest", "left", "right", "head", "talk", "chew", "yawn"}
                                     | ({"jaw"} if config["ubm"]["context"] == "grow" else set()))
    if config["ubm"]["context"] == "strict":
        assert (data["patches"] == 16).all()
    else:
        assert data["patches"].min() == 2 and data["patches"].max() == 8


def test_no_test_window_shares_samples_with_training(prepared):
    data = prepared[1]
    folds = ablation.split(data)
    trained = ~np.isin(data["activity"], ablation.IDLE)
    for fold in np.unique(folds):
        assert set(data["y_label"][trained & (folds != fold)]) == {0, 1, 2}
        train = np.flatnonzero(trained & (folds != fold))
        for i in np.flatnonzero(folds == fold):  # brute force, independent of overlaps()
            a, b = data["timestamps"][i] - data["patches"][i] / 2, data["timestamps"][i]
            stop = data["timestamps"][train]
            start = stop - data["patches"][train] / 2
            assert not ((start < b - 1e-6) & (stop > a + 1e-6)).any()
        assert not ablation.overlaps(data, trained & (folds != fold), folds == fold).any()


def test_overlap_is_found_when_a_split_ignores_blocks(prepared):
    data = prepared[1]
    even = np.arange(len(data["block"])) % 2 == 0
    assert ablation.overlaps(data, even, ~even)[even].mean() > 0.8
    other = dict(data, rec=np.where(even, 0, 1))  # equal clocks of two recordings do not overlap
    assert not ablation.overlaps(other, even, ~even).any()


def test_session_split_holds_out_whole_recordings():
    data = dict(rec=np.repeat([0, 1], 6), y_label=np.tile([0, 1, 2], 4), activity=np.tile(["rest", "left", "right"], 4))
    assert np.array_equal(ablation.split(data, "session"), data["rec"])
    assert ablation.split(subset(data, data["rec"] == 0), "session") is None


def test_tokens_are_aligned_cached_and_recomputed_when_the_signal_changes(recording, tmp_path):
    calls = []

    def loader(size, threads):
        calls.append(size)
        return fake_loader(size, threads)
    config = settings()
    data = subset(ablation.windows([recording], config)[0], slice(0, 40))
    args = (data["timestamps"], data["patches"], config["ubm"], tmp_path / "e.npz", loader)
    tokens, _ = ablation.embed(recording, *args)
    assert tokens.shape == (40, 4, 8, 5)
    for row, n in zip(tokens, data["patches"]):
        assert np.isnan(row[:, :8 - n]).all()
        assert np.array_equal(row[2, 8 - n:, 4], np.arange(n)) and (row[2, 8 - n:, 3] == 2).all()
    again, _ = ablation.embed(recording, *args)
    assert np.array_equal(tokens, again, equal_nan=True) and len(calls) == 1
    ablation.embed({**recording, "eeg": recording["eeg"] + 1.0 * (np.arange(4) == 0)}, *args)
    assert len(calls) == 2


def test_pooling_modes():
    tokens = np.full((1, 4, 8, 2), np.nan)
    tokens[0, :, 4:, 0] = np.arange(4) + 10 * np.arange(4)[:, None]
    tokens[0, :, 4:, 1] = 1
    assert ablation.pool(tokens)[0].tolist() == [16.5, 1]
    assert ablation.pool(tokens, last=1)[0].tolist() == [18, 1]
    assert ablation.pool(tokens, "electrode", 2)[0, :, 0].tolist() == [2.5, 12.5, 22.5, 32.5]


def test_false_questions_and_delay():
    config = settings()
    n = 40  # 20 s per block
    data = dict(block=np.repeat([0, 1, 2, 3], n), activity=np.repeat(["left", "rest", "talk", "right"], n),
                timestamps=np.arange(4 * n) * 0.5, status=np.full(4 * n, "ok"),
                cue_t=np.repeat(np.arange(4) * n * 0.5 - 2, n))
    sure = np.eye(3)[np.repeat([1, 0, 1, 1], n)]  # wrong while talking, and left instead of right
    asked = ablation.questions(data, sure, True, config)
    row = ablation.proposal_scores(data, asked, config)
    assert row["by_activity"]["rest"] == 0 and row["by_activity"]["talk"] > 0
    assert row["false_per_min"] == pytest.approx(row["by_activity"]["talk"] / 2)
    assert row["idle_minutes"] == dict(rest=pytest.approx(1 / 3), talk=pytest.approx(1 / 3))
    assert row["hit_rate"] == 0.5 and row["median_delay_s"] == pytest.approx(2 + 2.5)
    data["status"][:] = "head_motion"
    assert ablation.questions(data, sure, True, config) == []
    assert len(ablation.questions(data, sure, False, config)) == len(asked)


def test_average_does_not_hide_participants_a_system_failed_on():
    row = dict(balanced_accuracy=.5, false_per_min=1.0, hit_rate=.5, median_delay_s=None,
               matched_false_per_min=1.0, by_activity=dict(rest=1.0))
    results = dict(a=dict(systems=dict(x=row)), b=dict(systems=dict(x={**row, "matched_false_per_min": None})))
    assert ablation.average(results)["x"]["matched_false_per_min"] is None
    assert ablation.average(dict(a=results["a"]))["x"]["matched_false_per_min"] == 1


@pytest.mark.parametrize("context", ("grow", "strict"))
def test_whole_comparison(recording, tmp_path, monkeypatch, context):
    monkeypatch.setattr(ablation, "CACHE", tmp_path)
    monkeypatch.setattr("telekinetic.decoders.TorchDecoder.max_steps", 40)
    rec = dict(recording)
    meta = rec.pop("meta")
    path = save_recording(tmp_path / "a.npz", **rec, **meta)
    config = settings(context=context)
    result = ablation.run_participant("sim", [path], config, fake_loader)
    assert set(result["systems"]) == {t for t, *_ in ablation.systems(config["ubm"])} and result["synthetic"]
    assert result["systems"]["UBM + LDA + cổng"]["balanced_accuracy"] > 0.5
    text = ablation.report(dict(sim=result, other=result), config)
    assert "MÔ PHỎNG" in text and "yawn" in text


def test_alpha_cues_open_the_eyes_after_every_closed_cue():
    cues = alpha_cues()
    labels = [c[0] for c in cues]
    assert all(labels[i + 1] == "open" for i, label in enumerate(labels) if label == "closed")
    assert labels.count("closed") == labels.count("rest") == labels.count("open") == 10
    assert all(labels.count(a) == 5 for a in ablation.IDLE)
    assert 10 < sum(c[1] for c in cues) / 60 < 11.5


def test_alpha_task_leaves_the_live_tasks_alone():
    before = copy.deepcopy(CFG)
    assert CFG["ubm"]["task"] == "alpha"
    assert list(ablation.task_config(CFG)["tasks"]) == ["closed"]
    assert CFG == before and "closed" not in CFG["tasks"]
    assert ablation.task_config(settings()) == settings()
    with pytest.raises(ValueError):
        ablation.task_config(settings(task="other"))


@pytest.mark.parametrize("context", ("grow", "strict"))
def test_alpha_comparison(tmp_path, monkeypatch, context):
    monkeypatch.setattr(ablation, "CACHE", tmp_path)
    monkeypatch.setattr("telekinetic.decoders.TorchDecoder.max_steps", 40)
    rec = make_recording(alpha_cues(repetitions=1), seed=3)
    config = settings(task="alpha", context=context)
    data = ablation.windows([rec], ablation.task_config(config))[0]
    assert np.array_equal(data["y_label"] == 1, data["activity"] == "closed")
    assert set(data["y_label"]) == {0, 1} and "open" not in data["activity"]
    meta = rec.pop("meta")
    path = save_recording(tmp_path / "a.npz", **rec, **meta)
    result = ablation.run_participant("sim", [path], config, fake_loader)
    assert result["folds"] == 2 and result["purged"] == 0
    assert result["systems"]["UBM + LDA + cổng"]["balanced_accuracy"] > 0.8
    assert "closed" not in result["systems"]["UBM + LDA + cổng"]["by_activity"]
    text = ablation.report(dict(sim=result), ablation.task_config(config))
    assert "Đoán mò = 0.50" in text and "nhắm mắt" in text


@real
def test_real_token_layout_and_shapes():
    """Tokens are channel-major and a perturbed patch moves its own token most."""
    import torch
    encoder, where = ub.load_encoder("tiny", 1), ub.positions()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 4, 1600)).astype(np.float32)
    base = ub.encode_tokens(encoder, x, where)
    assert base.shape == (2, 4, 16, 192)
    order = [2, 0, 3, 1]  # reordering electrodes reorders the first axis and nothing else
    assert np.allclose(ub.encode_tokens(encoder, x[:, order], where[order]), base[:, order], atol=1e-3)
    for c, p in ((0, 0), (1, 15), (3, 7)):
        y = x.copy()
        y[:, c, p * ub.PATCH:(p + 1) * ub.PATCH] = 3 * rng.normal(size=ub.PATCH)
        moved = np.linalg.norm(ub.encode_tokens(encoder, y, where) - base, axis=-1)[0]
        assert np.unravel_index(moved.argmax(), moved.shape) == (c, p)
    for patches in (2, 7, 8):
        assert ub.encode_tokens(encoder, x[..., -patches * ub.PATCH:], where).shape == (2, 4, patches, 192)
    assert not any(p.requires_grad for p in encoder.parameters()) and torch.is_grad_enabled()


@real
def test_package_processor_agrees_with_our_positions(recording):
    import mne
    from universal_brain import load_processor
    from telekinetic import CHANNELS, FS
    raw = mne.io.RawArray(recording["eeg"][:FS * 60].T * 1e-6, mne.create_info(list(CHANNELS), FS, "eeg"),
                          verbose="ERROR").set_montage("standard_1005")
    inputs = load_processor(ub.WEIGHTS / "tiny", device="eeg")(raw, starts=[8], duration=8)
    assert inputs["x"].shape == (1, 4, 1600)
    assert np.allclose(inputs["channel_positions"][0], ub.positions(), atol=1e-5)
    signal = ub.package_signal(recording["eeg"][:FS * 60], "tiny")
    assert np.allclose(signal[1600:3200].T, inputs["x"][0], atol=1e-3)


def test_volunteer_cues_follow_the_recording_guide():
    cues = volunteer_cues(full=True)
    labels = [c[0] for c in cues]
    assert set(labels) <= set(TEXT) and cues == volunteer_cues(full=True) != volunteer_cues(seed=1, full=True)
    order = list(dict.fromkeys(c[2] for c in cues))  # every block in one piece, 6 to 12 shuffled
    assert order[:5] == [1, 2, 3, 4, 5] and order[-1] == 13 and sorted(order) == list(range(1, 14))
    assert len({tuple(dict.fromkeys(c[2] for c in volunteer_cues(seed, full=True))) for seed in range(5)}) > 1
    assert [c[2] for c in cues] == [b for b in order for c in cues if c[2] == b]
    count = {block: [c[0] for c in cues if c[2] == block and c[0] != "break"] for block in range(1, 14)}
    assert count[2] == count[5] == ["clench"] * 10
    assert count[3] == ["cmd_close", "cmd_clench", "pause"] * 30
    assert all(4 <= c[1] <= 6 for c in cues if c[0] in ("cmd_close", "pause"))
    assert count[4] == ["closed_only", "open"] * 10 and count[11] == ["turn_closed", "open"] * 6
    assert count[9] == ["blink"] * 20 and count[10] == ["turn"] * 20
    assert [count[b] for b in (6, 7, 8, 12)] == [["talk"], ["chew"], ["yawn"], ["free"]]
    # The wearer cannot read with closed eyes: the next beep must mean "open" or "clench and open".
    after = {"closed": "open", "closed_only": "open", "turn_closed": "open", "cmd_close": "cmd_clench"}
    assert all(labels[i + 1] == after[label] for i, label in enumerate(labels) if label in after)
    seconds = {label: sum(c[1] for c in cues if c[0] == label) for label in ("rest", "closed")}
    assert seconds == dict(rest=150, closed=150)
    assert 25 < sum(c[1] for c in cues) / 60 < 28


def test_short_volunteer_session_keeps_every_kind_of_trial():
    cues, full = volunteer_cues(), volunteer_cues(full=True)
    labels = [c[0] for c in cues]
    assert set(labels) == {c[0] for c in full} and 11 < sum(c[1] for c in cues) / 60 < 13
    order = list(dict.fromkeys(c[2] for c in cues))
    assert order[:4] == [1, 2, 3, 4] and sorted(order) == [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]
    count = {label: labels.count(label) for label in set(labels)}
    assert (count["cmd_close"], count["clench"], count["closed_only"], count["blink"], count["turn"]) == (15, 10, 6, 10, 10)
    after = {"closed": "open", "closed_only": "open", "turn_closed": "open", "cmd_close": "cmd_clench"}
    assert all(labels[i + 1] == after[label] for i, label in enumerate(labels) if label in after)


def test_volunteer_session_records_every_cue(tmp_path, monkeypatch):
    from telekinetic import live
    from telekinetic.sources import ReplaySource
    monkeypatch.setattr(live, "tones", lambda *pairs: None)
    cues = volunteer_cues(trials=2, full=True)[:9] + volunteer_cues(trials=2, full=True)[11:22]  # blocks 1 to 3, shortened
    cues = [(label, min(seconds, 3), block) for label, seconds, block in cues]
    sim = make_recording(cues, seed=5, lead=4.0)
    saved = load_recording(live.record(ReplaySource(sim, speed=40), cues, tmp_path / "v.npz", subject="sim"))
    assert [(c[0], c[3]) for c in saved["cues"]] == [(c[0], c[2]) for c in cues]
    assert all(abs((stop - start) - c[1]) < 1e-6 for (_, start, stop, _), c in zip(saved["cues"], cues))
    assert len(saved["eeg"]) > 256 * sum(c[1] for c in cues) * 0.95 and saved["meta"]["subject"] == "sim"


def test_simulated_volunteer_clenches_and_turns_only_when_cued():
    cues = [c for c in volunteer_cues(trials=2) if c[2] in (2, 3, 10)]
    rec = make_recording(cues, seed=5)
    muscle, turning, level = np.abs(np.diff(rec["eeg"][:, 0])), np.abs(rec["imu"][:, 4]), {}
    for label, start, stop, _ in rec["cues"]:
        lo, hi = np.searchsorted(rec["eeg_t"], (start + 0.7, start + 1.5))
        a, b = np.searchsorted(rec["imu_t"], (start + 0.7, start + 1.5))
        level.setdefault(label, []).append((muscle[lo:hi].mean(), turning[a:b].mean()))
    low = [v for label in ("cmd_close", "pause", "break") for v in level[label]]
    assert min(m for m, _ in level["clench"] + level["cmd_clench"]) > 2 * max(m for m, _ in low)
    assert min(t for _, t in level["turn"]) > 5 * max(t for _, t in low)
