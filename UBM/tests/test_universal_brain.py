"""Signal preparation for the Universal Brain encoder. No weights or extra packages needed."""
import numpy as np

from telekinetic import universal_brain as ub


def test_context_never_crosses_a_block_or_lost_data():
    block = np.array([0] * 10 + [1] * 4 + [1] * 3)
    stamps = np.arange(17) * 0.5
    stamps[14:] += 7  # data lost inside block 1
    patches = ub.context_patches(stamps, block)
    assert patches.tolist() == [2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 2, 3, 4, 5, 2, 3, 4]
    assert (ub.context_patches(stamps, block, 2) == 2).all()


def test_simple_features_are_averaged_over_the_same_context():
    x = np.arange(12.0)[:, None]
    out = ub._look_back(x, np.arange(12) * 0.5, np.repeat([0, 1], 6), most=4)[:, 0]
    assert out.tolist() == [0, .5, 1, 2, 3, 4, 6, 6.5, 7, 8, 9, 10]


def test_window_ends_where_the_original_window_ends():
    eeg = np.zeros((256 * 20, 4))
    eeg[256 * 10] = 1000  # a click at 10 s
    eeg += np.random.default_rng(0).normal(size=eeg.shape)
    x = ub.prepare_signal(eeg)
    before, after = ub.cut(x, [256 * 10 - 8, 256 * 10 + 64], 8)
    assert before.shape == (4, 800)
    assert np.abs(before).max() < 10 and np.abs(after[:, -60:]).max() > 15


def test_signal_is_causal_scaled_and_survives_gaps():
    rng = np.random.default_rng(1)
    eeg = rng.normal(100, 20, (256 * 30, 4))
    eeg[1000:1020, 2] = np.nan
    eeg[:5, 1] = np.nan
    x = ub.prepare_signal(eeg)
    assert x.shape == (200 * 30, 4) and np.isfinite(x).all() and np.abs(x).max() <= 20
    low, middle, high = np.percentile(x, (25, 50, 75), axis=0)
    assert np.allclose(middle, 0, atol=1e-6) and np.allclose(high - low, 1)
    changed = eeg.copy()
    changed[256 * 20:] = rng.normal(100, 20, (256 * 10, 4))
    # Up to the single scale factor per channel, the past does not depend on the future.
    a, b = x[:200 * 19], ub.prepare_signal(changed)[:200 * 19]
    assert min(np.corrcoef(a[:, c], b[:, c])[0, 1] for c in range(4)) > 1 - 1e-9


def test_electrodes_are_on_the_right_side_of_the_head():
    tp9, af7, af8, tp10 = ub.positions()
    assert tp9[0] < -0.05 and af7[0] < -0.03 and af8[0] > 0.03 and tp10[0] > 0.05
    assert af7[1] > 0.04 > tp9[1] and np.abs(ub.positions()).max() < 0.15
