# Telekinetic: progress so far

Status on 2026-12-31. Sections 1 to 3, 4.1 to 4.3 and 6 describe `main` on 2026-12-26, after merging `abstract2-control` (commit `85173c5`).

**Goal:** control a myCobot robot arm from a Muse 2 EEG headband (4 electrodes: TP9, AF7, AF8, TP10), using a "two-key" rule. Key 1 is a brain signal that proposes an action. Key 2 is a separate confirmation, normally a jaw clench. The arm should move only when both agree.

## Where we stand

- **The software chain exists end to end**, from headband to arm command, and all 218 automated tests passed on 26 Dec (section 6).
- **Meta's Universal Brain Model (UBM) is implemented as an offline comparison only.** It cannot move the arm. It has now been compared with EEGNet and raw alpha on public data and on five eyes-closed recordings of four of our own people (in `data/`; sections 4.4 to 4.6). The question of false questions is not settled.
- **No decoder has been shown to read imagined movement reliably.** On public Muse 2 data, no decoder clearly beats a control that sees only eye, muscle and movement signals.
- **The most useful next step is recording more real people** (section 7).

## 1. What is in the repo

| Folder | What it does | Key 1 | Key 2 |
|---|---|---|---|
| [muse-eeg](muse-eeg/) | Connects to the Muse 2, streams it over LSL, plots it and checks signal quality | - | - |
| [muse-mycobot-bci](muse-mycobot-bci/) | Live arm control | Eyes closed: alpha power above a personal threshold | None, repeat of key 1, jaw clench, or a blink/clench combo |
| [noise-filtering-and-translation-pipeline](noise-filtering-and-translation-pipeline/) | Filters noise, guesses the intended action, asks the wearer, then acts | EEGNet: imagined left or right fist | None, repeat of the thought, or jaw clench |
| [UBM](UBM/) | Full copy of the pipeline above, plus the UBM comparison | Same live path; UBM is offline only | Same |

The two control programs are independent. They use different key 1 signals and different arm servers.

## 2. Timeline

| Date | Work |
|---|---|
| 7-8 Dec | First prototype: replay recorded EEG through a decoder and safety gate, no hardware |
| 21-22 Dec | Muse 2 monitor with signal quality checks and 30-second reports |
| 23 Dec | Two-key arm control, headband reconnection, Raspberry Pi arm server that stops on serial faults |
| 24 Dec | Control through Minh's arm API, practice mode, eye/jaw state display, guided raw recording |
| 24 Dec | Noise-filtering pipeline with EEGNet; benchmark on public Muse 2 data |
| 25 Dec | Blink and clench combos; first UBM test on the public data; branches merged into `main` |
| 25 Dec | `UBM/` folder: offline comparison, then the eyes-closed task |

## 3. The new code: Universal Brain Model

### What it is

UBM is a large EEG model that Meta trained in advance. We keep it frozen and use it to turn a stretch of EEG into a vector of numbers. A small classifier trained per person then decides between "select" and "no select".

The question, from [instructions.md](instructions.md): **does UBM ask fewer false questions than EEGNet while the wearer is idle, talking, chewing, yawning or moving their head?**

### What was added

`UBM/` is a copy of the noise-filtering pipeline with these changes:

| File | Change |
|---|---|
| [ablation.py](UBM/telekinetic/ablation.py) | New. Runs UBM beside the existing decoders on the same windows, data splits and question rule, then writes the report |
| [universal_brain.py](UBM/telekinetic/universal_brain.py) | Extended: per-token output, longer contexts, optional use of Meta's own preprocessing |
| [protocol.py](UBM/telekinetic/protocol.py) | Two new recording scripts: eyes closed (about 11 min) and imagined movement (about 9 min), both with talking, chewing, yawning, head movement and clenching |
| [public_data.py](UBM/telekinetic/public_data.py) | Can download 3 small public recordings (15 MB) instead of the full set (178 MB) |
| [simulate.py](UBM/telekinetic/simulate.py), [training.py](UBM/telekinetic/training.py), [config.toml](UBM/config.toml) | Simulated idle activities, reusable cross-validation, and a `[ubm]` settings section |
| [test_ablation.py](UBM/tests/test_ablation.py) | New tests for the points that could fail silently |

### How it works

1. Raw EEG is filtered to 0.1-75 Hz with 50/60 Hz notches, resampled from 256 to 200 Hz and scaled per electrode.
2. The frozen encoder (`tiny` by default) produces one token per electrode per 0.5 s. Tokens are cached on disk.
3. Tokens are averaged, over the whole context or only the last 2 s, and passed to LDA or logistic regression.
4. The report gives balanced accuracy, false questions per idle minute (also per activity), hit rate, delay after the cue and encoder time.

| Setting | Options |
|---|---|
| Task | `alpha` (default): eyes closed means select. `imagery`: imagined left/right fist |
| Context | `grow` (default): 1 s after a cue, growing to 4 s. `strict`: exactly 8 s, as in Meta's training, but slower to respond |

### Safeguards

- UBM is not in the list of decoders that live control can load, and a test fails if live, gate or arm code mentions it.
- Training and test windows never share samples: data is split by whole cues or whole recordings.
- The original 1-40 Hz preprocessing gives identical output with and without the UBM path.
- An eye/muscle/movement control and a simple band-power baseline see the same seconds of signal as UBM.

### What we learned about UBM

| Assumption in `instructions.md` | Finding |
|---|---|
| Needs 8 s windows | It also accepts shorter ones, down to 1 s |
| Token order unknown | Electrode by electrode, each in time order. Tested with the real weights |
| Electrode positions unknown | Computed from the standard montage; they match Meta's own processor |
| Meta's preprocessing can be reused | Only offline: its filters look about 16 s into the future. We default to causal filters, so input differs slightly from Meta's training |
| Sessions are stored as XDF | This project stores `.npz` files, so the comparison reads those |

### Run it

```powershell
cd UBM
.\run.cmd ablation --subject P01                  # record one person, about 11 min, sound on
.\run.cmd ubm --subject P01                       # compare the decoders
.\run.cmd ubm --subject P01 --context strict      # the same with exact 8 s windows
.\run.cmd ubm --public --workers 3                # imagined movement on 3 public recordings
```

The recording screen still says "Luôn mở mắt" (always keep your eyes open). Ignore it during the eyes-closed cues. Reports go to `UBM/results/`.

## 4. Results so far

### 4.1 Imagined movement on public Muse 2 data

Rest, left or right; chance is 0.33. "Same recording" uses 17 recordings, "other days" uses all 30. UBM is `tiny` with up to 4 s of context.

| Decoder | Same recording | Other days |
|---|---|---|
| Band powers + LDA, 4 s context | 0.68 | 0.55 |
| **UBM + LDA** | **0.68** | **0.64** |
| ShallowConvNet | 0.67 | 0.56 |
| Band powers + LDA, 1 s | 0.66 | 0.54 |
| Control: eyes, muscles, movement, 4 s context | 0.64 | 0.55 |
| EEGNet (current live model) | 0.63 | 0.54 |
| Control, 1 s | 0.61 | 0.53 |
| Alpha power + LDA | 0.49 | 0.42 |

- **Within a recording, UBM beats EEGNet** (+0.05, p = 0.001) but not the control with the same context (+0.04, p = 0.28). EEGNet sees only 1 s; with 1 s of context, UBM's lead over it is smaller (+0.03, p = 0.057).
- **On other days, UBM's lead shrinks once the comparison is fair.** After normalising every recording, UBM scored 0.67, the control 0.63, and simple band powers combined with the control features 0.72. Adding UBM to the control gave 0.74, not clearly better than 0.72.
- **So UBM has not yet shown a clear benefit over simple features** for imagined movement.

p-values are not corrected for multiple comparisons. The normalised figures come from an unfinished local check that is not in Git.

### 4.2 Eyes, blinks and clenches on one real wearer

From [ub-experiment/](ub-experiment/), merged from `abstract2-control`. One person, two recordings (24 and 25 Dec), 2 s windows.

| Test | Alpha score | Band powers | UBM |
|---|---|---|---|
| Open or closed eyes, same session | 0.94 | 0.84 | 0.94 |
| Open or closed eyes, new session | 0.77 / 0.89 | 0.50 / 0.65 | 0.77 / 0.86 |
| Open, closed, blink or clench, new session | - | 0.57 / 0.50 | **0.79 / 0.79** |

New-session cells show both directions: 24 to 25 Dec, then 25 to 24 Dec.

- For open or closed eyes alone, UBM is no better than the simple alpha score the arm control already uses.
- UBM holds up better across sessions when telling four states apart. This is one person, so treat it as a lead, not a result.

### 4.3 First run of the new comparison

Run for this summary on 26 Dec with the default settings (`tiny`, up to 4 s of context). The networks are retrained in every run, so their rows move: the saved report of 25 Dec (`UBM/results/ubm_public_tiny_grow.md`) has EEGNet at 0.57 and 1.86 and ShallowConvNet at 0.64 and 2.34; the UBM and control rows are the same.

**Three real public recordings, imagined movement** (average; chance is 0.33):

| Decoder | Balanced accuracy | False questions per idle minute | Cues answered correctly | False questions per minute at a matched hit rate* |
|---|---|---|---|---|
| EEGNet | 0.55 | 1.99 | 0.55 | 0.90 |
| ShallowConvNet | 0.66 | 2.34 | 0.63 | 1.45 |
| UBM + LDA | 0.59 | 2.97 | 0.53 | 1.13 |
| UBM + LDA, last 2 s only | 0.59 | 2.08 | 0.55 | 0.90 |
| Control, same context | 0.60 | 3.44 | 0.62 | 1.40 |

*Lowest rate at any threshold that still gets at least half of the cues right. The threshold is picked on the test data, so use this column only to compare decoders.

UBM did not ask fewer false questions than EEGNet here. Three recordings that differ widely (EEGNet ranges from 0.29 to 0.70) are too few to conclude anything, and they contain rest but no talking, chewing, yawning or head movement.

**Simulated eyes-closed recording:** both context modes ran to the end with the real encoder. EEGNet and UBM both reached 1.00 balanced accuracy because the simulated signal is easy, so this shows only that the software works.

The encoder took about 40-55 ms per 4 s window on the public recordings and 95 ms per 8 s window on the simulated one, on this laptop's CPU with other jobs running.

### 4.4 Two-key benchmark on public data (27 Dec; EEGNet added 28 Dec)

Universal Brain as Key 1 (eyes closed), then the live jaw-clench detector as Key 2, against EEGNet (the pipeline's decoder, trained end to end) and the live raw-alpha threshold. Two public Muse 2 datasets: A = 13 people, 61 sessions of eyes open/closed rest; B = 27 people with clenches (eyes closed), blinks and head turns. Full report: [paper/main.pdf](paper/main.pdf); how to rerun: [benchmark/README.md](benchmark/README.md).

| Key 1 test (AUROC, 2 s windows) | Raw alpha | Band powers + LR | EEGNet | UBM + LR |
|---|---|---|---|---|
| A, new session of a known person | 0.74 | 0.85 | 0.82 | 0.84 |
| A, person never seen | 0.74 | 0.86 | 0.85 | **0.90** |
| B, calibrated on the person | 0.88 | 0.83 | 0.83 | 0.87 |
| Trained on A, tested on B | **0.90** | 0.63 | 0.71 | 0.78 |

| Both keys on B, calibrated | Commands carried out (of 520, 26 people) | Unintended commands in 73 eyes-open minutes (24 people) |
|---|---|---|
| Clench only | 360 | 190 |
| Raw alpha, then clench | 313 | 34 |
| EEGNet, then clench | 335 | 107 |
| UBM, then clench | 340 | 104 |

- **Two keys work, but unevenly** (eyes open): the clench removes 75 % of the unintended commands UBM alone would issue after calibration (EEGNet 75 %, raw alpha 90 %; without calibration 57 %, 49 %, 81 %). The other way round, UBM removes only 45 % to 50 % of the clench detector's own unintended commands and EEGNet 35 % to 44 %; raw alpha removes 82 % to 92 %.
- **UBM is the better Key 1 where raw alpha is weak** (dataset A, mostly home recordings; only the result for unseen people survives correction for multiple tests, the one for a new session has Holm p = 0.12), level with it after calibration in lab recordings, and worse when moved to a new dataset.
- **UBM against EEGNet:** higher mean AUROC in all four tests (+0.02 to +0.07), but none of the differences survives correction for multiple tests (smallest Holm p = 0.12), and with both keys the two are level. On our own first five sessions (P00 to P04, four people) EEGNet was more accurate in four once trained on the wearer, so the ordering is not settled.
- **UBM carries out more commands than raw alpha (65 % against 60 %, uncorrected p = 0.048, so not secured) but issues more unintended ones** (uncorrected p = 0.011), mostly during head turns. The cause is mainly the clench detector, which misfires when the head turns (6.7 against 0.4 per minute at rest); the calibrated UBM proposes equally often at rest and while turning (5.8 per minute), so it stops too few of those misfires. The public data have no motion-sensor signals, so the motion veto could not be applied.
- **The clench detector is all or nothing per person:** at least 90 % of clenches found for 17 of 26 people, at most 20 % for 7. Resting noise at the ear electrodes predicts which.
- Not enough to replace the live Key 1 yet. Next: our own recordings, see [VOLUNTEER_RECORDING_GUIDE.md](VOLUNTEER_RECORDING_GUIDE.md).

### 4.5 Is UBM better than EEGNet? Where it stands (30 Dec)

**Short answer:** on public data UBM is ahead of EEGNet in all four tests, with and without data from the wearer, but no lead is statistically secured. Our own recordings are the exception: once trained on the wearer, EEGNet is better there; without wearer data the two are a near tie. On our headband raw alpha beats both in every session.

Public data (section 4.4), UBM against EEGNet, 2 s windows:

| Key 1 test | EEGNet | UBM | Difference | p | p after Holm (12 tests) |
|---|---|---|---|---|---|
| A, new session of a known person | 0.82 | 0.84 | +0.02 | 0.64 | 1.00 |
| A, person never seen | 0.85 | 0.90 | +0.05 | 0.013 | 0.12 |
| B, calibrated on the person | 0.83 | 0.87 | +0.04 | 0.084 | 0.34 |
| Trained on A, tested on B | 0.71 | 0.78 | +0.07 | 0.019 | 0.13 |

Our own recordings, no data from the wearer (decoders and thresholds trained on public dataset A only; AUROC, eyes closed against all eyes-open cues):

| Session | Raw alpha | EEGNet | UBM |
|---|---|---|---|
| P00 (Viet, same person as P01, earlier session) | 0.93 | 0.76 | 0.63 |
| P01 | 0.98 | 0.76 | 0.88 |
| P02 | 0.92 | 0.90 | 0.80 |
| P03 | 0.97 | 0.87 | 0.83 |
| P04 | 0.88 | 0.47 | 0.73 |
| Mean | 0.94 | 0.75 | 0.78 |

| The same decoders, then clench (P01 to P04) | Commands carried out, of 60 | Unintended | Unintended with motion veto |
|---|---|---|---|
| Raw alpha, threshold from dataset A | 47 | 2 | 2 |
| EEGNet | 47 | 88 | 31 |
| UBM | 51 | 60 | 11 |
| Raw alpha, threshold from the wearer's block 1 | 55 | 11 | 4 |

Our own recordings, trained on the wearer (the project's comparison, five folds of whole cues within one session; alpha + LDA is raw alpha in its trained form):

| Session | Balanced accuracy: alpha + LDA | EEGNet | UBM | False questions per idle minute: alpha + LDA | EEGNet | UBM |
|---|---|---|---|---|---|---|
| P00 (Viet, same person as P01, earlier session, alpha protocol) | 0.85 | 0.80 | 0.83 | 1.78 | 0.74 | 0.74 |
| P01 (short volunteer session) | 0.97 | 0.89 | 0.80 | 0.22 | 0.66 | 1.11 |
| P02 (short volunteer session) | 0.89 | 0.94 | 0.80 | 1.12 | 0.67 | 1.34 |
| P03 (short volunteer session) | 0.93 | 0.89 | 0.82 | 1.10 | 1.10 | 2.21 |
| P04 (short volunteer session) | 0.77 | 0.75 | 0.55 | 1.33 | 2.43 | 2.65 |
| Mean | 0.88 | 0.85 | 0.76 | 1.11 | 1.12 | 1.61 |

- **For UBM:** higher mean AUROC than EEGNet in all four public tests and at 1, 2 and 4 s windows, with a frozen encoder. The largest leads are on unseen people and the unseen dataset, where it also reports eye closure sooner (1.8 s against 4.3 s for unseen people).
- **Not proven:** no difference survives correction for the twelve tests. The four tests share people and recordings, so they are not four independent confirmations.
- **No gain in use:** with the clench confirmation, UBM carries out 340 of 520 commands and EEGNet 335 (p = 0.50), with 104 and 107 unintended commands.
- **No data from the wearer, our headband:** UBM and EEGNet are close (mean AUROC 0.78 and 0.75; UBM ahead in 2 of 5 sessions). With the clench key UBM does somewhat better (51 against 47 commands, fewer unintended). But against quiet eyes-open rest alone UBM is the weaker one (0.68 against 0.90): it tells closed eyes from activity better than from sitting still.
- **Trained on the wearer:** EEGNet is more accurate than UBM in 4 of 5 sessions and UBM asks more false questions in 4 of 5 (equal on P00). On P04, whose ear contact was poor for the first minutes, UBM was close to chance (0.55) while EEGNet kept 0.75.
- **Raw alpha:** highest AUROC in all five sessions without any training, and as accurate as EEGNet when trained on the wearer (0.88 against 0.85).
- **Raw alpha is not a like-for-like competitor.** It is a hand-written rule built on the known effect of eye closure; only its threshold comes from data. It never sees the answers it is scored on, so the result is valid, but the task was chosen because alpha marks it. Its first place means closed-eye detection does not need a learned decoder, not that UBM or EEGNet are weaker in general. Only UBM against EEGNet compares two methods that learn from the same examples. For imagined movement (section 4.1) there is no such rule.
- **Open question:** why our recordings go the other way when trained on the wearer. The public tests that train on the wearer (+0.02 new session, +0.04 calibrated) favour UBM. The two are not directly comparable: ours train and test within one session and score balanced accuracy, not AUROC. That accuracy is per segment of about 4 s: windows with muscle activity, head movement or a bad signal are rejected first (the same ones for every decoder), and a segment with less than a quarter of its windows left counts as wrong (5 of 316). UBM also sees up to 4 s there, EEGNet 1 s. They also compare closed eyes with quiet rest only (talking, chewing and the other activities are scored for false questions but never trained on), and quiet rest is where UBM is weak on our headband. Five sessions from four people (P00 and P01 are the same person) are too few to tell whether the headband, the people or the protocol is the cause.
- **Caveats on our own sessions:** all of this is produced by [benchmark/volunteer_pilot.py](benchmark/volunteer_pilot.py), which maps the volunteer cue names onto the comparison's inside the script; short cues cannot trigger a question; the gates ran on default thresholds for P02, P03 and P04; "rest" includes the pauses after commands; each network was trained once. P00's EEGNet row was 0.82 and 0.59 in an earlier run with other settings (`run.cmd ubm`), so differences of that size in one session mean nothing.
- **Caveats on the public run:** EEGNet used the pipeline's recipe untuned and each network was trained once; in the dataset A tests its threshold comes from one held-out fold, not five (AUROC is unaffected).
- **What the paper claims:** UBM is ahead of EEGNet throughout the public data, by a margin not yet secured; our own recordings are the exception once EEGNet is trained on the wearer; neither replaces raw alpha on our headband. More volunteers, on more than one day each, are what would settle it.

### 4.6 Volunteer recordings so far (short session, 28 and 29 Dec)

Both keys as the live system runs them: raw alpha at the ear electrodes as Key 1, with its threshold from block 1, then the live clench detector as Key 2. No decoder is trained here.

| | P01 | P02 | P03 | P04 |
|---|---|---|---|---|
| Commands carried out, of 15 | 13 | 14 | 15 | 13 |
| Cued clenches found with eyes open, of 10 | 10 | 10 | 10 | 7 |
| Unintended commands in the session | 1 | 3 | 4 | 3 |
| The same with the motion veto | 1 | 1 | 1 | 1 |
| Median time from "close eyes" cue to Key 1 | 3.9 s | 3.3 s | 3.1 s | 3.1 s |

- **The two keys carry out 55 of 60 cued commands** across four people, with one unintended command per session left after the motion veto.
- **P03 is the cleanest session:** strong alpha at both ears and every command carried out.
- **P04's contact settled during the recording.** Mains pickup at TP9 fell more than tenfold over the first six minutes, and the two eyes-closed cues of block 1 show almost no alpha while later ones do. Wait for the contact to settle before starting block 1.
- **UBM calibrated on block 1 alone is not usable** (all four people): two 30 s cues per class are too few to set its threshold: it either almost never fires (P02, P04) or fires through much of the eyes-open time (P03: half of the chewing, three quarters of the blinking). Raw alpha with the same calibration does not have this problem.
- **The motion veto is active for 41 % to 78 % of free use** at its default thresholds, which is too sensitive.

## 5. Known issues

1. **Robot model: resolved (28 Dec).** The arm is a myCobot **280 Pi**, which is what all code and docs target (`pymycobot.MyCobot280`, its serial settings and joint limits). The earlier mention of a 320 in `instructions.md` was a mistake.
2. **"Key 1" means different things.** The paper and `muse-mycobot-bci` use eyes-closed alpha. The live EEGNet pipeline uses imagined movement. The UBM comparison supports both, but each needs its own recording.
3. **Merged but not tried on hardware here.** The merge of `85173c5` added three combos (`elbow`, `twist`, `lean`) and a new detector for held clenches, which now need 1.8 s instead of 1.2 s. The automated tests pass; the headband and arm were not tested after the merge.
4. **Duplicated code.** `UBM/` is a full copy of the pipeline, so every fix must be made twice.
5. **Dependencies will break.** scikit-learn 1.14 removes the `C` option used in `ablation.py`, and MNE 1.14 removes the `standard_1005` montage name used in `universal_brain.py`. `requirements.txt` does not cap either version.
6. **Hardware status is unclear.** The `muse-mycobot-bci` README says nothing has run on real hardware, yet the repo contains results from a real wearer. Whether the arm has moved from EEG is not recorded.
7. **UBM's weights are licensed for non-commercial use only** (CC BY-NC 4.0).

## 6. What was checked for this summary

Run on 2026-12-26 on copies of the code, Windows, Python 3.13:

| Test suite | Result |
|---|---|
| `UBM` | 67 passed, including the tests with the real `tiny` weights |
| `noise-filtering-and-translation-pipeline` | 46 passed |
| `muse-mycobot-bci` | 105 passed (rerun after the merge) |

The `ubm` command also ran end to end three times (section 4.3). With all three running at once, the 11-minute simulated recording took 13 to 15 minutes to process.

Not checked: the headband, the arm, and the `muse-eeg` smoke test. The figures in sections 4.1 and 4.2 were copied from saved reports, not recomputed.

## 7. Next steps

- [x] Confirm the arm model: myCobot 280 Pi
- [x] First four short volunteer sessions (P01 to P04)
- [ ] Record 20 to 24 people on two days each ([VOLUNTEER_RECORDING_GUIDE.md](VOLUNTEER_RECORDING_GUIDE.md))
- [ ] Decide from those recordings whether UBM asks fewer false questions than EEGNet, and whether either beats the control (state after five sessions: section 4.5)
- [x] Merge `85173c5`
- [ ] Try the new combos and the 1.8 s held clench in practice mode, then on the arm
- [ ] Choose one key 1 signal for the paper and the live system
- [ ] Compare the confirmation conditions A, B and C on real people, in wrong commands per minute
- [ ] Cap the scikit-learn and MNE versions, and merge `UBM/` back into the pipeline folder
- [ ] Run the arm in dry-run mode, then with motion enabled and someone at the power switch

## More detail

- [UBM/README.md](UBM/README.md): commands and settings (Vietnamese)
- [BENCHMARK_HANDOFF.md](noise-filtering-and-translation-pipeline/BENCHMARK_HANDOFF.md): full public benchmark (Vietnamese)
- [guidance.txt](guidance.txt): everyday commands and demo order (Vietnamese)
- [muse-mycobot-bci/docs](muse-mycobot-bci/docs/): architecture, calibration, hardware safety
