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
