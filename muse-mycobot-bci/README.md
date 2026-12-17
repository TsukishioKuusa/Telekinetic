# Muse 2 → myCobot 280 Pi replay prototype

This Python 3.11+ laptop demo replays a synthetic four-channel EEG stream,
scores relative alpha power, applies a fail-closed motion gate, and writes
dry-run log lines. It does not connect to a Muse or a robot. The score
threshold in `configs/dry_run.toml` is specific to the checked-in synthetic
fixture and is not a wearer-calibrated trigger.

## Install and run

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

## Real-time data

`examples/realtime_basics.py` shows the pattern on its own: a producer thread
puts random numbers on a queue, and the main loop prints what arrived each
second. `muse-mycobot live` applies the same pattern to the pipeline: a
random-number EEG source (`acquisition/live.py`) streams 256 Hz samples in real
time, `WindowAssembler` builds one-second windows, and the decoder and gate run
as each window completes. A Muse 2 source can replace it with the same
`start`/`read`/`stop` interface.

```sh
python examples/realtime_basics.py
muse-mycobot live --config configs/dry_run.toml --seconds 20
muse-mycobot live --config configs/dry_run.toml --seconds 20 --arm-demo --robot dry-run
muse-mycobot sequence --config configs/dry_run.toml --robot dry-run
```

### Two-key gate (Abstract 2)

`live` runs the two-key gate in `control/two_key.py`. Key 1 is the alpha
decoder's accepted request, which selects the pose chain. Key 2 depends on
`--condition` (default `[two_key] condition`):

| Condition | Key 2 | Runs when |
|---|---|---|
| `none` (A) | none | key 1 is accepted |
| `neural` (B) | idle, then the neural state again | both happen within `confirm_window_s` |
| `clench` (C) | jaw clench (`decoding/clench.py`) | a clench starts within `confirm_window_s` |

The clench detector is deterministic DSP on TP9/TP10: band power from 25 to
100 Hz with the mains frequency excluded, compared with an adaptive baseline.
Keep the jaw relaxed during the first `warmup_s` seconds, while that baseline
is learned. In condition B, repeating the eyes-closed state is a placeholder
for a distinct second state such as mental arithmetic. The random source
simulates a wearer: spontaneous alpha and clenches, plus confirmations that
follow a selection with `confirm_probability`.

```sh
muse-mycobot live --config configs/dry_run.toml --seconds 30 --arm-demo --condition clench
```

With `--robot`, each confirmed request starts the `[sequence] demo` pose chain
on a background thread. Every step is checked against the joint limits, speed
cap and per-step travel cap in `[robot]`, and a gate STOP or Ctrl+C aborts it.
`--robot mycobot` uses pymycobot (`pip install -e ".[robot]"`) and is pending
hardware verification: run `muse-mycobot sequence --robot mycobot` under
supervision first, without EEG control.

## Layout

`src/muse_mycobot/` contains replay acquisition, signal validation and
decoding, the motion gate, dry-run logger, and intentionally unimplemented
hardware adapter stubs. `configs/` holds the demo settings, `tests/fixtures/`
contains synthetic data, and `docs/` describes the architecture, calibration,
hardware prerequisites, and safety requirements. Local captures,
calibrations, and logs are ignored by Git.

See [architecture](docs/architecture.md), [calibration](docs/calibration.md),
and [hardware and safety](docs/hardware.md) before considering any future
hardware work.
