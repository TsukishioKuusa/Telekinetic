"""Calibration, model files, closed-loop sessions and scoring, on synthetic recordings only."""
import numpy as np
import pytest

from telekinetic import live, load_config
from telekinetic.decoders import DECODERS, TorchDecoder, load_model, merge
from telekinetic.pipeline import Pipeline
from telekinetic.protocol import calibration_cues, extract_windows, session_cues, subset
from telekinetic.simulate import make_recording
from telekinetic.sources import ReplaySource
from telekinetic.training import (assign_folds, calibrate_gates, compare_session, cross_validate,
                                  score_session, segment_score, summarise, train_user)

CFG = load_config()
TASKS = list(CFG["tasks"])


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    TorchDecoder.max_steps = 500  # enough for the easy synthetic signals
    folder = tmp_path_factory.mktemp("model")
    rec = make_recording(calibration_cues(TASKS, repetitions=3), seed=0)
    info, warnings = train_user(rec, CFG, folder)
    return folder, rec, info, warnings


def test_protocols_are_balanced():
    cues = calibration_cues(TASKS)
    assert sum(c[1] for c in cues) == 318
    assert {k: sum(c[0] == k for c in cues) for k in ("rest", *TASKS)} == dict(rest=12, left=12, right=12)
    cues = session_cues(TASKS, 0)
    assert sum(c[1] for c in cues) == 360 and sum(c[0] in TASKS for c in cues) == 12


def test_windows_and_folds(trained):
    folder, rec, _, warnings = trained
    assert not warnings
    with np.load(folder / "windows.npz") as f:
        data = {k: f[k] for k in f.files}
    n = len(data["y_label"])
    assert data["X_eeg"].shape == (n, 4, 256) and data["X_imu"].shape == (n, 6, 52)
    assert set(data["y_label"]) == {0, 1, 2} and data["ok"].mean() > 0.8
    for t, block, y in zip(data["timestamps"], data["block"], data["y_label"]):
        label, start, stop, _ = rec["cues"][block]
        assert start + 2 <= t <= stop and label == ["rest", *TASKS][y]
    folds = assign_folds(data)
    for block in set(data["block"]):  # overlapping windows stay on one side
        assert len(set(folds[data["block"] == block])) == 1
    for fold in set(folds):
        assert set(data["y_label"][folds == fold]) == {0, 1, 2}


def test_every_decoder_survives_saving_and_brain_decoders_learn(trained):
    fresh = make_recording(calibration_cues(TASKS, repetitions=1), seed=5)
    for name in DECODERS:
        model, cfg = load_model(trained[0], name, CFG)
        data = extract_windows(fresh, cfg)
        data = subset(data, data["ok"])
        p = model.predict(data)
        assert p.shape == (len(data["y_label"]), 3) and np.allclose(p.sum(1), 1, atol=1e-5)
        if name != "artifact":
            assert (p.argmax(1) == data["y_label"]).mean() > 0.8, name


def test_two_class_lda_matches_scikit_learn():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    data = dict(X_eeg=rng.normal(0, 1, (100, 4, 256)) * (1 + y[:, None, None]))
    model = DECODERS["psd_lda"]().fit(data, y, 2)
    x = (model.features(data) - model.mean) / model.std
    reference = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5]).fit(x, y)
    np.testing.assert_allclose(model.predict(data), reference.predict_proba(x), atol=1e-6)


def test_changed_tasks_need_a_new_calibration(trained):
    with pytest.raises(ValueError):
        load_model(trained[0], "eegnet", {**CFG, "tasks": dict(math="A", music="B")})


def test_too_little_clean_data_is_an_error(tmp_path):
    rec = make_recording(calibration_cues(TASKS, repetitions=1), seed=0)
    rec["eeg"][:, 1] = 0  # electrode not touching
    with pytest.raises(ValueError):
        train_user(rec, CFG, tmp_path)


def test_missing_imu_is_reported():
    rec = make_recording(calibration_cues(TASKS, repetitions=1), seed=0)
    rec["imu"], rec["imu_t"] = rec["imu"][:0], rec["imu_t"][:0]
    assert calibrate_gates(rec, CFG)[1]


class RecordingArm:
    def __init__(self):
        self.moves = []

    def act(self, label):
        self.moves.append(label)

    def stop(self):
        pass


def test_closed_loop_session(trained, tmp_path, monkeypatch):
    """Think, get asked, clench, the arm receives exactly the intended actions."""
    monkeypatch.setattr(live, "ROOT", tmp_path)
    cues = [("left", 12, 0), ("rest", 10, 1), ("head", 8, 2), ("right", 12, 3)]
    decoder, cfg = load_model(trained[0], "eegnet", CFG)
    source = ReplaySource(make_recording(cues, seed=11, lead=3.0), speed=5)
    arm = RecordingArm()
    result = live.run_live(source, Pipeline(cfg, decoder), arm, lsl=False, cues=cues, sound=False)
    assert result["finished"] and [c[0] for c in result["cues"]] == ["left", "rest", "head", "right"]
    rec = dict(zip(("eeg", "eeg_t", "imu", "imu_t"), live.join(result["parts"])), cues=result["cues"],
               meta=dict(condition="C", live_events=result["events"]))
    score = score_session(rec, [e for e in result["events"] if e["kind"] == "command"], ["rest", *TASKS])
    assert (score["correct_action"], score["rest_quiet"], score["head_quiet"]) == (1, 1, 1), result["events"]
    assert score["wrong_per_min"] == 0 and set(arm.moves) == {"left", "right"}
    rows = compare_session(rec, CFG, trained[0])
    assert next(iter(rows.values())) == score and len(rows) == 4


def test_scores():
    rec = dict(cues=[("left", 0, 10, 0), ("rest", 10, 20, 1), ("head", 20, 30, 2), ("right", 30, 40, 3)])
    commands = [dict(t=3, label="left"), dict(t=12, label="left"), dict(t=33, label="left")]
    r = score_session(rec, commands, ["rest", "left", "right"])
    assert (r["correct_action"], r["rest_quiet"], r["head_quiet"], r["median_delay_s"]) == (0.5, 0, 1, 3)
    assert r["wrong_per_min"] == pytest.approx(3)


def test_rejected_segments_count_as_wrong():
    data = dict(block=np.repeat([0, 1], 16), y_label=np.repeat([0, 1], 16), ok=np.repeat([True, False], 16))
    probs = np.eye(2)[data["y_label"]]
    assert summarise(*segment_score(data, probs, False, 2), 2)["balanced_accuracy"] == 1
    gated = summarise(*segment_score(data, probs, True, 2), 2)
    assert (gated["balanced_accuracy"], gated["coverage"], gated["accuracy_when_guessing"]) == (0.5, 0.5, 1)


def test_cross_validation_finds_nothing_in_noise():
    rng = np.random.default_rng(0)
    block = np.repeat(np.arange(30), 16)
    data = dict(X_eeg=rng.normal(0, 10, (480, 4, 256)), X_raw=rng.normal(0, 10, (480, 4, 256)),
                X_imu=rng.normal(0, 1, (480, 6, 52)), ok=np.ones(480, bool), y_label=block % 3, block=block)
    systems = [("psd", "psd_lda", True), ("muse", "muse", False)]
    for row in cross_validate(data, 3, assign_folds(data), systems=systems).values():
        assert row["balanced_accuracy"] < 0.6


def test_merge_does_not_change_defaults():
    merged = merge(CFG, dict(jaw=dict(rms_min_uv=99)))
    assert merged["jaw"]["rms_min_uv"] == 99 and CFG["jaw"]["rms_min_uv"] != 99
