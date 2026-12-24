# Muse 2 → myCobot 280 Pi

Two-key control of a myCobot 280 Pi with a Muse 2 headband (Abstract 2). The
laptop reads the EEG stream that `../muse-eeg` publishes over LSL, decodes it
and decides; `pi/arm_server.py` on the Pi moves the arm. Python 3.11+ on the
laptop. Neither the live chain nor the arm server has run on real hardware
yet.

```
Muse 2 --BLE--> muse-eeg (LSL) --> muse-mycobot run --TCP--> pi/arm_server.py --> arm
```

## Two-key gate

Key 1 is eyes-closed alpha: relative 8-13 Hz power on TP9/TP10 at or above the
wearer's threshold, accepted by the fail-closed motion gate. Key 2 depends on
the condition and must come within T (`confirm_window_s`, 3 s):

| Condition | Key 2 |
|---|---|
| A `none` | none: key 1 runs the arm directly |
| B `neural` | an idle second, then the neural state again |
| C `clench` | a jaw clench, detected from 25-100 Hz muscle activity on TP9/TP10 |

When both keys agree, the laptop sends the `[two_key] command` sequence to the
Pi. In condition B, repeating eyes-closed alpha stands in for a distinct second
state such as mental arithmetic. A signal fault, stale data or a lost stream
stops the arm and disarms the gate until the session is restarted.

## Run a session

1. Start the headband stream: `muse-eeg/start_lsl.py` (see its README) and keep
   its window open. Check that every channel reads "Ổn định".
2. In this folder, once: `python -m pip install -e ".[lsl,dev]"`.
3. Calibrate the wearer (about 1.5 minutes, follow the prompts and beeps):

   ```sh
   muse-mycobot calibrate --config configs/dry_run.toml
   ```

   Use the suggested threshold below. Do not use it if a WARNING appears.
4. Rehearse without the arm, then with it:

   ```sh
   muse-mycobot run --config configs/dry_run.toml --condition clench --threshold 0.42 --arm
   muse-mycobot run --config configs/dry_run.toml --condition clench --threshold 0.42 --arm \
       --robot pi --pi-host <PI_TAILSCALE_IP>
   ```

Without `--arm` every request is blocked, which shows the decoding safely.
Each session writes a JSON-lines event log to `logs/` (windows, scores, clenches,
selections, runs, stops) for comparing the conditions. Start the Pi side as
described in [pi/README.md](pi/README.md).

## Facial states without the arm

`muse-mycobot face` prints, live, whether the eyes are open or closed and every
jaw clench together with the eyes state just before it: "MỞ MẮT rồi NGHIẾN
RĂNG" or "NHẮM MẮT rồi NGHIẾN RĂNG". It never talks to the Pi.

```sh
muse-mycobot face --config configs/dry_run.toml            # threshold from the newest calibration
muse-mycobot face --config configs/dry_run.toml --verbose  # also the alpha score of every second
```

The eyes state changes only after `--confirm` seconds in a row agree (default
2). Seconds with jaw muscle noise are skipped for the eyes, since the noise
hides alpha. `--log face.jsonl` keeps every second and event.

## Replay demo

```sh
python -m pip install -e ".[dev]"
muse-mycobot replay --config configs/dry_run.toml --input tests/fixtures/synthetic_eeg.csv
muse-mycobot replay --config configs/dry_run.toml --input tests/fixtures/synthetic_eeg.csv --arm-demo
python -m pytest -q
```

The first replay remains disarmed and logs the candidate pose as
`decision=BLOCKED reason=demo_not_armed`. The second explicitly arms only the
dry-run gate and logs `decision=ACCEPTED` with the symbolic `DEMO_POSE` name.
This flag does not enable physical movement.

## Layout

`src/muse_mycobot/` contains CSV replay and the LSL stream reader, signal
validation, the alpha decoder and clench detector, the motion gate and two-key
gate, calibration, the session loop and the link to the Pi. `pi/` holds the
arm server and its poses. `configs/` holds the settings, `tests/fixtures/`
contains synthetic data, and `docs/` describes the architecture, calibration,
hardware prerequisites, and safety requirements. Local captures,
calibrations, and logs are ignored by Git.

See [architecture](docs/architecture.md), [calibration](docs/calibration.md),
and [hardware and safety](docs/hardware.md) before running the arm.
