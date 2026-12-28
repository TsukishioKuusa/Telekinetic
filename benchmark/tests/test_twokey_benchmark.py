"""The parts of the two-key benchmark that could be wrong without anyone noticing. Synthetic data only."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import twokey_benchmark as t  # noqa: E402

FS = t.FS


def recording(seconds=60, segments=(), gaps=(), cues=(), eeg=None, **more):
    rng = np.random.default_rng(0)
    eeg = rng.standard_normal((seconds * FS, 4)) * 10 if eeg is None else eeg
    return dict(id="x", dataset="B", subject="s", session="1", place="lab", task="BT", eeg=eeg,
                segments=list(segments), gaps=np.array(gaps, int), cues=np.array(cues, int), mains=50.0, **more)


def with_scores(rec, positive, length=1.0):
    """A recording with its window table and a score that is 1 inside the given seconds."""
    rec["ends"], rec["valid"], rec["label"] = t.window_table(rec, length)
    rec["eyes"] = np.array([t.EYES.get(k, -1) for k in rec["label"]])
    scores = np.zeros(len(rec["ends"]))
    for lo, hi in positive:
        scores[(rec["ends"] > lo * FS) & (rec["ends"] <= hi * FS)] = 1.0
    return scores


def test_windows_never_cross_a_gap_or_a_change_of_state():
    rec = recording(30, segments=[("open", 0, 10 * FS), ("closed", 10 * FS, 30 * FS)], gaps=[20 * FS])
    ends, valid, label = t.window_table(rec, 2.0)
    starts = ends - 2 * FS
    assert not valid[(starts < 20 * FS) & (ends > 20 * FS)].any()
    assert valid[~((starts < 20 * FS) & (ends > 20 * FS))].all()
    closed = label == "closed"
    assert (starts[closed] >= 10 * FS + t.TRIM).all() and (ends[closed] <= 30 * FS).all()
    assert (ends[label == "open"] <= 10 * FS).all()
    assert (label[(starts < 10 * FS) & (ends > 10 * FS)] == "").all()


def test_alpha_score_is_the_live_one():
    from muse_mycobot.decoding.signal import relative_alpha_power
    from muse_mycobot.types import EEGWindow, SignalQuality
    rng = np.random.default_rng(1)
    times = np.arange(FS) / FS
    samples = rng.standard_normal((4, FS)) * 5 + 20 * np.sin(2 * np.pi * 10 * times)
    live, quality = relative_alpha_power(EEGWindow(("TP9", "AF7", "AF8", "TP10"), samples, FS, times, 0.0, 1.0))
    assert quality == SignalQuality.VALID
    assert t.relative_alpha(samples[None])[0] == pytest.approx(live, rel=1e-9)


def test_key1_is_accepted_once_per_closure_and_respects_the_cooldown():
    rec = recording(40)
    scores = with_scores(rec, [(5, 9), (10, 11), (20, 30)])
    asked = t.proposals(rec, scores, 0.5) / FS
    # Each closure is accepted at its first positive window, never again while it lasts.
    assert list(asked) == [5.5, 10.5, 20.5]
    scores = with_scores(rec, [(5, 6), (7, 8), (9, 10)])
    assert list(t.proposals(rec, scores, 0.5) / FS) == [5.5, 9.5]  # 7.5 falls inside the cooldown


def test_an_unusable_window_cannot_propose():
    rec = recording(20, gaps=[6 * FS])
    scores = with_scores(rec, [(5, 8)])
    asked = t.proposals(rec, scores, 0.5)
    assert len(asked) and not np.isin(asked, rec["ends"][~rec["valid"]]).any()


def test_cue_hits_and_unexplained_onsets():
    cues = np.array([10, 13, 16]) * FS
    onsets = (np.array([10.8, 12.9, 16.1, 20.0]) * FS).astype(int)
    hit, extra = t.cue_hits(onsets, cues)
    assert list(hit) == [True, False, True]
    assert list(extra) == [int(12.9 * FS), 20 * FS]


def test_two_keys_need_key1_shortly_before_the_clench():
    rec = recording(40, segments=[("rest_closed", 0, 40 * FS)])
    scores = with_scores(rec, [(10, 12)])
    rec["clench"] = (np.array([5.0, 11.0, 14.5, 15.5, 30.0]) * FS).astype(int)
    fired = t.activations(rec, scores, 0.5, "two_key") / FS
    # 14.5 is within 3 s of the last positive window (12.0); 15.5 is not.
    assert list(fired) == [11.0, 14.5]
    assert list(t.activations(rec, scores, 0.5, "key2")) == list(rec["clench"])
    assert list(t.activations(rec, scores, 0.5, "key1") / FS) == [10.5]


def test_a_clench_before_any_positive_window_does_not_fire():
    rec = recording(20, segments=[("rest_open", 0, 20 * FS)])
    scores = with_scores(rec, [(10, 20)])
    rec["clench"] = np.array([int(10.2 * FS)])  # Key 1's first positive window ends at 10.5 s
    assert len(t.activations(rec, scores, 0.5, "two_key")) == 0


def test_the_clench_detector_finds_bursts_and_ignores_rest():
    rng = np.random.default_rng(2)
    eeg = rng.standard_normal((40 * FS, 4)) * 5
    for second in (12, 18, 24):
        burst = slice(second * FS, second * FS + FS // 2)
        eeg[burst] += rng.standard_normal((FS // 2, 4)) * 150
    rec = recording(40, eeg=eeg, cues=np.array([12, 18, 24]) * FS)
    onsets = t.clench_onsets(rec, dict(window_samples=64, hop_samples=32, on_ratio=8.0, off_ratio=3.0, min_hops=2,
                                       release_ratio=2.0, release_hops=3, warmup_s=3.0))
    hit, extra = t.cue_hits(onsets, rec["cues"])
    assert hit.all() and len(extra) == 0


def _fake(subject, session, shift, seconds=40):
    """Eyes closed = a larger first feature; `shift` moves the whole recording (a session effect)."""
    rec = recording(seconds, segments=[("closed", 0, seconds // 2 * FS), ("open", seconds // 2 * FS, seconds * FS)])
    rec.update(subject=subject, session=session, id=f"{subject}_{session}", dataset="A", task="rest")
    rec["ends"], rec["valid"], rec["label"] = t.window_table(rec, 1.0)
    rec["eyes"] = np.array([t.EYES.get(k, -1) for k in rec["label"]])
    rng = np.random.default_rng(abs(hash((subject, session))) % 2**32)
    signal = (rec["eyes"] == 1) * 2.0 + shift
    rec["X"] = dict(alpha=signal + rng.standard_normal(len(signal)) * 0.3,
                    bands_lr=np.c_[signal, rng.standard_normal((len(signal), 3))] + rng.standard_normal((len(signal), 4)) * 0.3,
                    ubm_lr=np.c_[signal, rng.standard_normal((len(signal), 5))] + rng.standard_normal((len(signal), 6)) * 0.3)
    return rec


def test_thresholds_come_from_eyes_open_training_windows_only():
    train = [_fake("p1", "a", 0.0), _fake("p1", "b", 0.0)]
    fitted = t.fit_key1(train, ("closed", "open"), t.by_session)
    rows = t.train_rows(train, ("closed", "open"))
    alpha = np.concatenate([train[i]["X"]["alpha"][r] for i, r in rows])
    eyes = np.concatenate([train[i]["eyes"][r] for i, r in rows])
    assert fitted["alpha"][1] == pytest.approx(np.percentile(alpha[eyes == 0], t.OPEN_PERCENTILE))
    for system in t.FEATURE_SYSTEMS:
        score, threshold, held = fitted[system]
        assert threshold == pytest.approx(np.percentile(held, t.OPEN_PERCENTILE))
        test = _fake("p1", "c", 0.0)
        s = score(test["X"][system])
        assert (s[test["eyes"] == 1] >= threshold).mean() > 0.9
        assert (s[test["eyes"] == 0] >= threshold).mean() < 0.25


def test_no_protocol_trains_on_the_recording_it_tests(monkeypatch):
    a = [_fake(f"A_p{p}", s, 0.1 * p) for p in range(3) for s in "ab"]
    b = []
    for p in range(2):
        for task in t.B_TASKS:
            rec = recording(30, segments=[(k, i * 10 * FS, (i + 1) * 10 * FS) for i, k in enumerate(t.B_TASKS[task])])
            rec.update(subject=f"B_p{p}", session=task, id=f"B_p{p}_{task}", task=task)
            rec["ends"], rec["valid"], rec["label"] = t.window_table(rec, 1.0)
            rec["eyes"] = np.array([t.EYES.get(k, -1) for k in rec["label"]])
            rng = np.random.default_rng(p * 10 + len(task))
            signal = (rec["eyes"] == 1) * 2.0
            rec["X"] = dict(alpha=signal + rng.standard_normal(len(signal)) * 0.3,
                            bands_lr=np.c_[signal, rng.standard_normal((len(signal), 3))],
                            ubm_lr=np.c_[signal, rng.standard_normal((len(signal), 5))])
            b.append(rec)
    seen, original = [], t.fit_key1

    def spy(train, kinds, group_of):
        seen.append([r["id"] for r in train])
        fitted = original(train, kinds, group_of)
        if fitted:
            fitted["_train"] = (lambda x, ids=tuple(seen[-1]): ids, 0.0, None)
        return fitted

    monkeypatch.setattr(t, "fit_key1", spy)
    monkeypatch.setattr(t, "apply_key1", lambda fitted, rec: {"_train": fitted["_train"][0](None)})
    designs = t.protocols(a, b, eegnet=False)
    jobs = {name: (set(train), set(test)) for name, train, _, test in t.eegnet_jobs(a, b)}
    assert all(not train & test for train, test in jobs.values())
    for name, pairs in designs.items():
        assert pairs, name
        for rec, out in pairs:
            trained = out["_train"]
            assert rec["id"] not in trained, name
            # EEGNet is trained by eegnet_jobs: the same training recordings, under the name protocols() asks for.
            unit = dict(A_subject=rec["subject"], A_session=rec["id"], B_calibrated=rec["subject"]).get(name)
            train, test = jobs[name if unit is None else f"{name}__{unit}"]
            assert train == set(trained) and rec["id"] in test, name
            if name == "A_subject":
                assert all(not i.startswith(rec["subject"]) for i in trained)
            if name == "A_session":
                assert all(i.startswith(rec["subject"]) for i in trained)
            if name == "A_to_B":
                assert all(i.startswith("A_") for i in trained)
            if name == "B_calibrated":
                assert trained == (f"{rec['subject']}_EB",) and rec["task"] != "EB"


def test_summaries_count_what_they_say():
    rec = recording(60, segments=[("rest_closed", 0, 20 * FS), ("clench_closed", 20 * FS, 40 * FS),
                                  ("rest_closed", 40 * FS, 60 * FS)], cues=np.array([22, 25, 28]) * FS)
    scores = with_scores(rec, [(0, 60)])
    rec["clench"] = (np.array([22.5, 25.5, 50.0]) * FS).astype(int)
    rows = t.twokey_summary([(rec, {"alpha": (scores, 0.5)})], "alpha", "two_key")["s"]
    assert rows["cues"] == 3 and rows["hits"] == 2 and rows["success"] == pytest.approx(2 / 3)
    assert rows["false_per_min_by"]["BT:rest_closed"] == pytest.approx(1 / (40 / 60))
    assert rows["false_per_min_by"]["BT:clench_closed"] == 0
    assert rows["false_per_min_open"] is None

    rec = recording(40, segments=[("closed", 0, 20 * FS), ("open", 20 * FS, 40 * FS)])
    rec.update(dataset="A", task="rest")
    scores = with_scores(rec, [(4, 20), (30, 31)])
    row = t.key1_summary([(rec, {"alpha": (scores, 0.5)})], "alpha")["s"]
    assert row["delay_s"] == pytest.approx(4.5) and row["detected_10s"] == 1.0
    assert row["false_per_min"] == pytest.approx(1 / (20 / 60))
    assert row["false_positive_rate"] == pytest.approx(2 / 35) and row["auroc"] is not None


def test_a_stricter_key1_never_adds_commands():
    rec = recording(60, segments=[("rest_open", 0, 30 * FS), ("clench_closed", 30 * FS, 60 * FS)],
                    cues=np.array([32, 35, 38]) * FS)
    rec.update(task="BT")
    scores = with_scores(rec, [(30, 60)]) + np.random.default_rng(3).uniform(0, 0.6, len(rec["ends"]))
    rec["clench"] = (np.array([5.0, 12.0, 32.5, 35.5, 38.5]) * FS).astype(int)
    held = scores[rec["label"] == "rest_open"]
    result = t.sweep([(rec, {s: (scores, 0.5) for s in t.SYSTEMS} | {"_open": {s: held for s in t.SYSTEMS}})])
    false = [result["alpha"][f"{p:g}"]["s"]["false_per_min"] for p in t.SWEEP]
    done = [result["alpha"][f"{p:g}"]["s"]["success"] for p in t.SWEEP]
    assert false == sorted(false, reverse=True) and done == sorted(done, reverse=True)
    assert done[0] == 1.0 and false[0] > false[-1]


def test_eegnet_score_of_a_long_window_is_the_mean_of_the_1_s_windows_inside():
    rec = recording(20, segments=[("open", 0, 20 * FS)])
    ends1 = t.window_table(rec, 1.0)[0]
    for length in (1.0, 2.0, 4.0):
        rec["ends"] = t.window_table(rec, length)[0]
        inside = t._inside(rec)
        assert inside.shape == (len(rec["ends"]), 2 * int(length) - 1)
        assert (ends1[inside].max(1) == rec["ends"]).all()
        assert (ends1[inside].min(1) - FS == rec["ends"] - int(length * FS)).all()


def test_eegnet_is_trained_and_thresholded_like_the_other_decoders(tmp_path, monkeypatch):
    from telekinetic.decoders import EEGNetDecoder
    monkeypatch.setattr(EEGNetDecoder, "max_steps", 150)
    monkeypatch.setattr(t, "EEGNET_DIR", tmp_path)

    def person(name, session, seed):
        """Eyes closed = a 10 Hz rhythm at the ear electrodes, 60 s of each state."""
        rng = np.random.default_rng(seed)
        eeg = rng.standard_normal((120 * FS, 4)) * 10
        eeg[:60 * FS, (0, 3)] += 25 * np.sin(2 * np.pi * 10 * np.arange(60 * FS) / FS)[:, None]
        rec = recording(120, segments=[("closed", 0, 60 * FS), ("open", 60 * FS, 120 * FS)], eeg=eeg)
        rec.update(dataset="A", subject=name, session=session, id=f"{name}_{session}")
        return rec

    train, test = [person("A_p1", "a", 1), person("A_p1", "b", 2)], person("A_p1", "c", 3)
    out = t.eegnet_train("A_session__x", train, ("closed", "open"), t.by_session, [test], threads=2)
    np.savez(t._eegnet_file("A_session__x"), **out)
    for rec in (*train, test):
        rec["ends"], rec["valid"], rec["label"] = t.window_table(rec, 2.0)
        rec["eyes"] = np.array([t.EYES.get(k, -1) for k in rec["label"]])
    # One whole session was held out, and its windows were scored by a network that never saw it.
    scored = [np.isfinite(out[f"oof_{rec['id']}"]) for rec in train]
    assert sorted(int(s.sum() > 0) for s in scored) == [0, 1]
    away = train[int(scored[1].any())]
    assert (scored[int(scored[1].any())] == np.isin(away["label1"], ("closed", "open"))).all()
    scores, threshold, held = t.eegnet_key1("A_session__x", train, ("closed", "open"), t.by_session, test, {})
    assert len(held) == int((away["eyes"] == 0).sum()) > 50
    assert threshold == pytest.approx(np.percentile(held, t.OPEN_PERCENTILE))
    assert (scores[test["eyes"] == 1] >= threshold).mean() > 0.9
    assert (scores[test["eyes"] == 0] >= threshold).mean() < 0.25
