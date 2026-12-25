# Architecture

Two hosts. The laptop has the Bluetooth link to the headband and does all the
decoding; the Raspberry Pi in the myCobot 280 Pi drives the arm.

On the laptop, `muse-eeg/start_lsl.py` publishes the raw 256 Hz stream over
LSL, with lost samples as NaN. `muse-mycobot run` reads it (`LSLSource`), cuts
it into one-second windows, and passes each window through the alpha decoder,
the fail-closed `MotionGate` and the `TwoKeyGate`, while the clench detector
watches the same samples for key 2. Only a stream from the same computer is
accepted, because the gate compares its time stamps with the local clock.

When both keys agree, the laptop sends one named sequence over TCP. The Pi
holds the poses, the joint limits, the per-step travel cap and the timeouts,
and checks every step against the arm's measured position. It refuses commands
while a sequence runs, requires a growing sequence number, and stops the arm
when the link drops or goes quiet for `link_timeout_s`. The laptop pings every
second and sends `stop` on any gate STOP or Ctrl+C.

The alpha threshold must come from `muse-mycobot calibrate` for each wearer;
the value in `configs/dry_run.toml` only suits the synthetic fixture. None of
this is a validated BCI.
