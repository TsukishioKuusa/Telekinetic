# Volunteer EEG recordings: what we need and how far we are

For the team members who recruit volunteers and run recording sessions.

This guide follows from the offline benchmark on public Muse 2 data ([paper/main.pdf](paper/main.pdf), numbers in [benchmark/results/summary.md](benchmark/results/summary.md)). The public data answered some questions and could not answer others. Each requirement below names the gap it closes.

## 1. Why we still need our own recordings

| What the public data could not show | What we must record |
|---|---|
| Head movement. Neither dataset released the headband's motion sensors, so the motion veto was never tested. Head turns caused 6 to 7 false clench detections per minute, and most of Universal Brain's extra unintended commands. | Accelerometer and gyroscope in every recording |
| The real command. In the public clench task the eyes stayed closed through twenty clenches. Live, the wearer closes the eyes, hears a beep, clenches once and opens the eyes. | Cued command trials in that exact order |
| Talking, chewing, yawning. Neither dataset contains them. | One minute of each |
| A proper calibration. We had to use a blink recording as the "eyes open" example. | Eyes open and eyes closed rest, two minutes each |
| A new day. Only the eyes-open/closed dataset had several sessions per person, and it had no clenches. | Two sessions per person on different days |
| Our own setup. Both datasets come from other labs, other software and 60 Hz mains. | Our headband, our software, 50 Hz mains |

## 2. Who and how many

- **Target: 20 to 24 volunteers, 2 sessions each, on different days.** Minimum useful: 12.
  - Basis: with 13 people a difference of 0.10 in AUROC between decoders did not survive correction for multiple tests. With 24 to 27 people, differences of 0.04 to 0.15 were visible (before correction).
- Adults who can sit still for 15 minutes and clench the jaw without pain. Note glasses, long hair over the ears, and ear piercings, since these affect the ear electrodes.
- Written consent before the first session. Store recordings under a code (`P01`, `P02`, ...), never a name. Keep the list linking codes to people outside the repo.

## 3. Before each session: contact check (about 3 minutes)

The jaw-clench detector worked for 17 of 26 public participants (at least 90 % of clenches found) and failed for 7 (at most 20 %). Noise at the ear electrodes while resting predicted which (Spearman rho = -0.73).

Measure the 25-100 Hz power of TP9 and TP10 during 30 seconds of rest, jaw relaxed, and take the noisier side:

| Resting 25-100 Hz power | In the public data | Action |
|---|---|---|
| Below about 90 µV² (the quieter half) | 98 % of clenches found on average | Record |
| About 90 to 500 µV² | Mixed: from 0 % to 100 % | Re-seat the headband, wet the ear electrodes, move hair, measure again |
| Above about 700 µV² | At most 20 % found | Do not record until it improves |

These limits come from 26 people and were chosen after seeing the results, so treat them as a starting point. Write the measured value into the session notes either way.

Also check:

- [ ] All four channels report "stable" in `muse-eeg/start_lsl.py --measure`.
- [ ] The motion stream is arriving (accelerometer and gyroscope).
- [ ] Phone Muse app closed, laptop on battery or a grounded charger, volunteer seated with back support.

## 4. Session protocol (12 minutes; 27 minutes for the full version)

Every block starts and ends with a marker. Every cued action gets its own marker at the beep.

| # | Block | Duration | What the volunteer does | Why |
|---|---|---|---|---|
| 1 | Calibration | 4 min | Eyes open on a fixed point 60 s, eyes closed 60 s, then both again. Blink naturally. | Trains Key 1 and sets its threshold |
| 2 | Clench calibration | 1 min | 10 single clenches, one per beep, 5 s apart, eyes open | Checks Key 2 for this person |
| 3 | Command trials | 6 min | 30 trials: beep, close eyes; second beep after 4 to 6 s, clench once, open eyes; rest 6 to 8 s | The real command. Gives the success rate and delay |
| 4 | Eyes closed, no clench | 2 min | 10 trials: close eyes for 6 s at the beep, open, no clench | Key 1 alone must not move the arm |
| 5 | Clench, eyes open | 2 min | 10 trials: clench once at the beep, eyes stay open | Key 2 alone must not move the arm |
| 6 | Talking | 1 min | Tell a story aloud, eyes open | Idle activity missing from public data |
| 7 | Chewing | 1 min | Chew gum or mime chewing | Same |
| 8 | Yawning, swallowing | 1 min | Slow yawns and swallows | Same |
| 9 | Cued blinks | 1 min | 20 blinks, one per beep, 3 s apart | Comparable with the public blink task |
| 10 | Head turns, eyes open | 1 min | 20 turns left-right, one per beep, 3 s apart | Tests the motion veto |
| 11 | Head turns, eyes closed | 1 min | 6 trials: close eyes at the beep and turn the head slowly left-right until the next beep 7 s later, then open | Key 1 is on, so only the veto and Key 2 protect the arm |
| 12 | Free use | 3 min | Read or watch the screen, shift in the chair, no commands | Natural idle time for the false-command rate |
| 13 | Closing rest | 1 min | Eyes open 30 s, eyes closed 30 s | Shows drift since block 1 |

### Short session (the default, about 12 minutes)

Volunteers found 27 minutes too long, so `UBM\run.cmd volunteer` records a shorter session with the same kinds of trial. `--full` records the table above.

| # | Block | Short session | Full session |
|---|---|---|---|
| 1 | Calibration | 2 min: eyes open 30 s, closed 30 s, twice | 4 min |
| 2 | Clench calibration | 10 clenches, 5 s apart | same |
| 3 | Command trials | 15 trials, rest 5 to 6 s | 30 trials, rest 6 to 8 s |
| 4 | Eyes closed, no clench | 6 trials | 10 trials |
| 5 | Clench, eyes open | left out: block 2 is the same action | 10 trials |
| 6-8 | Talking, chewing, yawning | 30 s each | 60 s each |
| 9 | Cued blinks | 10 | 20 |
| 10 | Head turns, eyes open | 10 | 20 |
| 11 | Head turns, eyes closed | 3 trials of 7 s | 6 trials |
| 12 | Free use | 1 min | 3 min |
| 13 | Closing rest | left out | 1 min |

What the short session costs: half the command trials per session, so each person's success rate is known less precisely (one trial is 7 % of 15, against 3 % of 30), and a third of the idle time for counting unintended commands. Two short sessions on different days give the same number of command trials as one full session, so keep the second day. It no longer shows drift within a session.

The recorder draws the order of blocks 6 to 12 afresh for every session and stores it in the file; the other blocks stay in place. A pause of 5 s (8 s in the full session) separates the blocks.

With closed eyes the volunteer cannot read, so the next beep always means "open the eyes" (in a command trial: "clench once, then open"). That is why the turns in block 11 are continuous, not one per beep. Explain this before starting.

**The robot arm stays disconnected in every volunteer session.** The recordings are replayed offline.

## 5. What every recording file must contain

- Raw EEG: TP9, AF7, AF8, TP10, 256 Hz, microvolts, **unfiltered**. Filters are applied later; a recording filtered at capture cannot be re-analysed.
- Motion: accelerometer (g) and gyroscope (deg/s), 52 Hz, on the same clock.
- Timestamps for every sample, from the stream clock. Do not close gaps: a Bluetooth dropout must stay visible as a jump in time. In the public home recordings 42 of 61 sessions had at least one dropout.
- Cue list: label, start time, stop time, trial number, on the same clock.
- Session notes: participant code, session number, date and time, age band, sex, glasses or hair notes, the contact-check values, block order, software commit, anything unusual.

The `.npz` format written by `UBM\run.cmd volunteer` holds all of the above except the session notes. In its cue list the fourth field is the block number of section 4.

## 6. What our tools already record, and what is missing

| Tool | Covers | Missing |
|---|---|---|
| `UBM\run.cmd volunteer --subject P01` (about 12 min, or 27 min with `--full`; with motion data) | The blocks of section 4. Saved as `UBM\recordings\P01\volunteer_<date>.npz` | The contact check of section 3 as a number on screen; session notes |
| `UBM\run.cmd ablation --subject P01` (about 11 min, with motion data) | Eyes closed, rest, head movement, talking, chewing, yawning, jaw clenching | Blocks 3, 4, 5 (command trials, eyes closed without clench, clench with eyes open), cued blinks, head turns with eyes closed |
| `muse-mycobot record` (about 3.5 min) | Cued blinks, 15 s eyes closed, cued clenches | No motion data; too little eyes-closed time |
| `muse-mycobot calibrate` | Alpha threshold and clench check | Does not save the raw signal |

**To do before the first volunteer:** add the contact check of section 3 to the start of a session, and run one pilot session with a team member. Try the protocol without a headband with `UBM\run.cmd volunteer --simulate --subject sim`.

## 7. When to accept a session

- [ ] Contact check passed, values written down
- [ ] All blocks present with markers (11 in the short session, 13 in the full one)
- [ ] No more than 5 % of samples lost to dropouts (our proposed limit, not a measured one)
- [ ] Motion data present for the whole session
- [ ] At least 12 of 15 command trials (25 of 30 in the full session) done as instructed (the operator notes the ones that were not)
- [ ] File copied to the shared drive under the participant code, not committed to Git

Reject and repeat a session if the contact check fails twice, or the motion stream is missing.

## 8. Progress

### Preparation

- [x] Offline benchmark on public data, with the questions it leaves open
- [ ] Consent form and data-handling note agreed
- [x] Recorder extended with blocks 3, 4, 5, 9, 11 (`UBM\run.cmd volunteer`); tested on simulated data only
- [ ] Contact check built into the recorder
- [ ] Pilot session with one team member, analysed end to end
- [ ] Decide whether the arm is a myCobot 280 Pi or a 320 (open in [PROGRESS.md](PROGRESS.md); not needed for recording)

### Volunteers

Copy one row per volunteer.

| Code | Consent | Session 1 date | Contact check S1 (µV²) | S1 accepted | Session 2 date | Contact check S2 (µV²) | S2 accepted | Notes |
|---|---|---|---|---|---|---|---|---|
| P01 | [ ] | | | [ ] | | | [ ] | |
| P02 | [ ] | | | [ ] | | | [ ] | |

### Analysis milestones

- [ ] 1 volunteer: pipeline runs on our format; contact-check limits look sensible
- [ ] 6 volunteers: first look at the motion veto during head turns (blocks 10, 11)
- [ ] 12 volunteers: repeat the benchmark with per-person calibration from block 1
- [ ] 20+ volunteers, 2 sessions: final comparison of Universal Brain against raw alpha, including new-day results

## 9. Questions these recordings will answer

1. Does the motion veto remove the unintended commands during head turns, and does Universal Brain's disadvantage there disappear? (blocks 10, 11)
2. With a proper calibration, does Universal Brain carry out more commands than raw alpha at the same unintended-command rate? (blocks 1, 3 to 5)
3. How often does either system move the arm while the wearer talks, chews or yawns? (blocks 6 to 8, 12)
4. Does a calibration from day 1 still work on day 2? (two sessions)
5. Do the contact-check limits of section 3 hold on our headband? (section 3 values against block 2 results)
