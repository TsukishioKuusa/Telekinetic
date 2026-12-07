# Architecture

The first demo is an in-process laptop pipeline: timestamped CSV replay, window
validation, alpha-power decoding, a fail-closed motion gate, and dry-run logging.
No hardware SDK is imported by the default install or CLI.

For a future two-host deployment, run Muse acquisition and decoding on a
Bluetooth-capable laptop. The laptop should send only named, time-bounded pose
requests. Put the final motion gate, timeout handling, pose configuration, and
serial driver on the Raspberry Pi. The Pi must independently verify a session
identifier and monotonically increasing sequence number, reject expired or
duplicate requests, and enforce freshness locally rather than trusting laptop
timestamps. Link loss must stop motion and require explicit re-arming.

The current threshold and demo pose are demonstration-only; they do not
constitute a validated BCI or a hardware command.
