# universal-brain on Muse 2: first look

Separate from the arm control (own venv, Python 3.13, torch). Nothing here talks to the arm.

```
cd ub-experiment
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 -m venv .venv
.venv/bin/pip install universal-brain
.venv/bin/python step1_smoke.py ../muse-mycobot-bci/data/raw/raw-<stamp>.csv tiny
.venv/bin/python step2_compare.py ../muse-mycobot-bci/data/raw/raw-<stamp>.csv tiny
```

- `muse_raw.py`: a `muse-mycobot record` CSV + cues as an MNE Raw (standard_1005 positions).
- `step1_smoke.py`: the tiny encoder runs on 4 Muse channels with 8, 2 and 1 s windows.
- `step2_compare.py`: alpha score vs band powers vs embeddings, same logistic regression,
  grouped 5-fold cross-validation (overlapping windows never split across folds).
- `realtime_prep.py`: causal filters, 256->200 Hz, scaling from the rest phase: what a live
  stream can do (the package's own processor filters and scales the whole file at once).

## Results, recording raw-20261224-172300 (one wearer, one session)

Balanced accuracy; `ub-rt` = embeddings with the live-stream preprocessing.

| window | task | alpha | bands | ub | ub-rt |
|---|---|---|---|---|---|
| 2 s | eyes open vs closed | 0.94 | 0.84 | 0.94 | 0.92 |
| 2 s | open / closed / blink / clench | 0.50 | 0.93 | 0.95 | 0.95 |
| 8 s | eyes open vs closed | 1.00 | 0.70 | 1.00 | 1.00 |
| 1 s | eyes open vs closed | 0.90 | 0.83 | 0.84 | 0.78 |
| 1 s | open / closed / blink / clench | 0.46 | 0.66 | 0.79 | 0.78 |

- The encoder accepts 2 s (and 1 s) windows; about 2 ms per window on an M4 (tiny, 5.6M).
- 2 s is the useful length: one classifier on the embeddings tells all four states apart.
- For eyes open vs closed alone, the alpha score is as good: no gain there.
- Train and test come from the same session; see step 3 for a new session.

## Step 3: train on one session, test on another (headband put on again)

`step3_cross_session.py A.csv B.csv`, 2 s windows, each recording preprocessed on its own.

| train -> test | task | alpha | bands | bands-norm | ub | ub-norm |
|---|---|---|---|---|---|---|
| 12-24 -> 12-25 | open vs closed | 0.77 | 0.50 | 0.74 | 0.77 | 0.76 |
| 12-24 -> 12-25 | 4 states | - | 0.57 | 0.62 | **0.79** | 0.70 |
| 12-25 -> 12-24 | open vs closed | 0.89 | 0.65 | 0.56 | 0.86 | 0.56 |
| 12-25 -> 12-24 | 4 states | - | 0.50 | 0.51 | **0.79** | 0.65 |

- Across sessions the embeddings keep 0.79 on the four states; band powers fall to 0.50-0.62.
- Subtracting the session's rest-phase mean ("-norm") does not help.
- Eyes open vs closed: no gain over the alpha score. In 12-25 the eyes-closed alpha drops
  after about 8 s (0.04-0.35 in its second half; 0.44-0.85 before): possibly the eyes
  opened early, so part of that phase may be mislabelled.
