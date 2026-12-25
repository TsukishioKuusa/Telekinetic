"""Signal path: filtering, gates, fusion and the real-time pipeline."""
import numpy as np
import pytest

from telekinetic import FS, load_config
from telekinetic.dsp import StreamFilter, design, fill_short_gaps
from telekinetic.fusion import Dialogue
from telekinetic.gates import JawGate, MotionGate
from telekinetic.pipeline import Pipeline, run_recording
from telekinetic.protocol import load_recording, save_recording
from telekinetic.simulate import make_recording

CFG = load_config()


class Always:
    """A decoder that is always sure the wearer thinks "left"."""

    def predict(self, data):
        assert data["X_eeg"].shape == data["X_raw"].shape == (1, 4, 256)
        assert np.isfinite(data["X_eeg"]).all()
        return np.array([[0.05, 0.9, 0.05]])


def tone(freq, amp, seconds=6):
    t = np.arange(seconds * FS) / FS
    return np.repeat((amp * np.sin(2 * np.pi * freq * t))[:, None], 4, axis=1), t


def rms(x):
    return np.sqrt(np.nanmean(x[-2 * FS:] ** 2))


def imu(seconds, start=0.0):
    t = start + np.arange(int(seconds * 52)) / 52
    x = np.zeros((len(t), 6))
    x[:, 2] = 1
    return x, t


def test_filter_removes_mains_and_drift_but_keeps_alpha():
    sos = design(CFG["eeg"]["band_hz"], 50)
    for freq, low, high in ((10, 0.95, 1.05), (50, 0, 0.01), (0.1, 0, 0.05), (90, 0, 0.05)):
        x, _ = tone(freq, 100, 12)
        gain = rms(StreamFilter(sos, 4).push(x)) / (100 / np.sqrt(2))
        assert low <= gain <= high, (freq, gain)


@pytest.mark.parametrize("sizes", [(12,), (1, 7, 50), (300,)])
def test_output_does_not_depend_on_chunk_size(sizes):
    rec = make_recording([("rest", 3, 0), ("jaw", 4, 0)], seed=3)
    rec["eeg"][500:512, 1] = np.nan
    rec["eeg"][900:1100, 2] = np.nan

    def run(steps):
        pipe, i, k, clean, decisions, jaw = Pipeline(CFG, Always()), 0, 0, [], [], []
        pipe.push_imu(rec["imu"], rec["imu_t"])
        while i < len(rec["eeg_t"]):
            n = steps[k % len(steps)]
            out = pipe.push_eeg(rec["eeg"][i:i + n], rec["eeg_t"][i:i + n])
            clean.append(out.clean)
            decisions += [(d.t, d.status) for d in out.decisions]
            jaw += out.jaw_onsets
            i, k = i + n, k + 1
        return np.vstack(clean), decisions, jaw

    a, b = run((len(rec["eeg_t"]),)), run(sizes)
    np.testing.assert_allclose(a[0], b[0], atol=1e-6)
    assert a[1:] == b[1:]
    assert a[2]


def test_lost_packet_is_bridged_but_long_gap_restarts_filter():
    x, _ = tone(10, 50)
    x[600:612] = np.nan
    y = StreamFilter(design([1, 40], 50), 4).push(x)
    assert np.isnan(y[600:612]).all() and np.isfinite(y[612:]).all()
    assert fill_short_gaps(y[500:756]) is not None
    x[600:700] = np.nan
    y = StreamFilter(design([1, 40], 50), 4).push(x)
    assert np.isnan(y[600:700 + FS]).all() and np.isfinite(y[700 + FS:]).all()
    assert fill_short_gaps(y[500:756]) is None


def test_missing_lsl_samples_are_reinserted():
    x, t = tone(10, 50, 3)
    pipe = Pipeline(CFG)
    pipe.push_eeg(x[:300], t[:300])
    out = pipe.push_eeg(x[312:400], t[312:400])
    assert len(out.t) == 100 and np.isnan(out.clean[:12]).all()


def test_jaw_gate_detects_clenches_not_blinks():
    rec = make_recording([("rest", 10, 0), ("jaw", 9, 0)], seed=1)
    onsets = np.array(JawGate(CFG["jaw"]).push(rec["eeg"], rec["eeg_t"]))
    jaw_start = rec["cues"][1][1]
    assert (onsets > jaw_start).all()
    assert len(onsets) == 4


def test_motion_gate_vetoes_movement_and_missing_imu():
    gate = MotionGate(CFG["motion"])
    assert gate.veto(0) == "no_imu"
    x, t = imu(4)
    x[104:130, 4] = 100
    gate.push(x[:100], t[:100])
    assert gate.veto(t[99]) is None
    gate.push(x[100:130], t[100:130])
    assert gate.veto(t[129]) == "head_motion"
    gate.push(x[130:], t[130:])
    assert gate.veto(t[-1]) is None
    assert gate.veto(t[-1] + 1) == "no_imu"


def test_head_motion_does_not_hide_the_next_clench():
    rec = make_recording([("rest", 5, 0), ("head", 10, 1), ("rest", 3, 2), ("jaw", 5, 3)], seed=11)
    out = run_recording(Pipeline(CFG), rec)
    start = rec["cues"][3][1]
    assert len(out.jaw_onsets) == 2 and min(out.jaw_onsets) > start


LABELS = ["rest", "left", "right"]
REST, LEFT, RIGHT = np.eye(3) * 0.85 + 0.05


def feed(dialogue, probs, count, t=0.0):
    events = []
    for _ in range(count):
        t += 0.25
        events += dialogue.neural(probs, t)
    return [(e["kind"], e["label"]) for e in events], t


def test_dialogue_asks_then_acts_only_after_a_clench():
    d = Dialogue(CFG["dialogue"], LABELS, "jaw")
    assert d.jaw(0.1) == []                          # nothing was asked
    assert feed(d, REST, 40)[0] == []                # rest never asks
    events, t = feed(d, LEFT, 24, 100)
    assert events == [("ask", "left")]               # asked once, not acted
    assert d.jaw(d.pending[1] + 0.1) == []           # too fast to be an answer
    (command,) = d.jaw(t)
    assert (command["kind"], command["label"]) == ("command", "left")
    assert d.jaw(t + 0.2) == []                      # one answer, one command


def test_dialogue_timeout_cancel_and_uncertain_thoughts():
    d = Dialogue(CFG["dialogue"], LABELS, "jaw")
    _, t = feed(d, RIGHT, 12)
    assert [e["kind"] for e in d.jaw(t + 5)] == ["timeout"]
    _, t = feed(d, RIGHT, 12, t + 20)
    assert [e["kind"] for e in d.cancel(t)] == ["cancel"]
    assert d.jaw(t + 1) == []
    assert feed(d, np.array([0.3, 0.4, 0.3]), 40, t + 20)[0] == []


def test_dialogue_other_conditions():
    d = Dialogue(CFG["dialogue"], LABELS, "none")
    assert feed(d, LEFT, 12)[0] == [("command", "left")]
    d = Dialogue(CFG["dialogue"], LABELS, "neural")
    events, t = feed(d, LEFT, 24)
    assert events == [("ask", "left"), ("command", "left")]
    d = Dialogue(CFG["dialogue"], LABELS, "neural")
    _, t = feed(d, LEFT, 12)
    assert ("command", "left") not in feed(d, RIGHT, 12, t)[0]


def two_key(eeg_edit=None, imu_edit=None, confirm=True):
    """Sure of "left" from the start, a clench at t=6. Returns the event kinds."""
    rng = np.random.default_rng(0)
    x, t = tone(10, 20, 9)
    x += rng.normal(0, 3, x.shape)
    if confirm:
        x[6 * FS:7 * FS] += rng.normal(0, 80, (FS, 4))
    m, mt = imu(9)
    if eeg_edit:
        eeg_edit(x)
    if imu_edit:
        m, mt = imu_edit(m, mt)
    rec = dict(eeg=x, eeg_t=t, imu=m, imu_t=mt)
    return [e["kind"] for e in run_recording(Pipeline(CFG, Always()), rec).events]


def test_command_needs_both_keys_and_all_gates():
    assert two_key() == ["ask", "command"]
    assert two_key(confirm=False) == ["ask", "timeout"] or two_key(confirm=False) == ["ask"]

    def shake(m, t):
        m[(t > 5.6) & (t < 6.6), 3] = 120
        return m, t

    assert two_key(imu_edit=shake) == ["ask", "cancel"]
    assert two_key(imu_edit=lambda m, t: (m[:0], t[:0])) == []

    def loose(x):
        x[:, 1] = 0

    assert two_key(eeg_edit=loose) == []


def test_reset_drops_pending_intent():
    pipe = Pipeline(CFG, Always())
    m, mt = imu(6)
    x, t = tone(10, 20, 6)
    pipe.push_imu(m, mt)
    assert pipe.push_eeg(x + np.random.default_rng(0).normal(0, 3, x.shape), t).decisions[-1].pending == "left"
    assert [e["kind"] for e in pipe.reset()] == ["cancel"]
    assert pipe.dialogue.pending is None and not pipe.dialogue.jaw(t[-1] + 1)


def test_recording_round_trip(tmp_path):
    rec = make_recording([("rest", 2, 0)])
    path = save_recording(tmp_path / "a.npz", rec["eeg"], rec["eeg_t"], rec["imu"], rec["imu_t"],
                          rec["cues"], **rec["meta"])
    back = load_recording(path)
    np.testing.assert_array_equal(back["eeg"], rec["eeg"])
    assert back["cues"] == rec["cues"] and back["meta"]["synthetic"]
