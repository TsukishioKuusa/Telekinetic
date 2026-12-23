# Arm server for the myCobot 280 Pi

`arm_server.py` runs on the Pi. It waits for a command from the laptop and
runs the matching pose sequence from `arm_config.json`, one checked step at a
time. It needs only Python 3.8 and, for the real arm, `pymycobot`. It has not
yet been run on a real arm.

## Run

Copy this folder to the Pi, then on the Pi:

```sh
python3 arm_server.py --host <PI_TAILSCALE_IP>                  # dry run: prints moves
python3 arm_server.py --host <PI_TAILSCALE_IP> --robot mycobot  # moves the arm
```

Anyone who can reach that address can move the arm: there is no password.
Keep someone next to the arm, ready to cut its power.

## Safety checks

- Every pose must lie inside `joint_min_deg`/`joint_max_deg`, checked when the
  server starts.
- No joint may travel more than `max_step_deg` in one step, measured from the
  arm's real position. A sequence that would start too far away is refused:
  move the arm close to `ready` by hand first.
- A step that does not finish within `step_timeout_s` stops the arm.
- A lost connection, or `link_timeout_s` seconds without any message, stops the
  arm. So does Ctrl+C, `kill`, or closing the SSH window.
- Commands that arrive while a sequence runs are refused, never queued.
- With `--robot mycobot` the server refuses to start while another program has
  the serial port open (two programs garble each other's replies), and names
  that program. It needs `sudo` without a password to see other users'
  programs; `--allow-shared-port` skips the check.
- A serial error never crashes the server: it stops the arm (retrying the stop
  three times) and then refuses all motion, replying `arm_fault`, until it is
  restarted. If even the stop fails it replies `stop_failed`: cut the power.

## Messages

One TCP connection on port 8765, one JSON object per line:

| Message | Effect |
|---|---|
| `{"seq": 1, "command": "demo"}` | run sequence `demo`; `seq` must grow on each command |
| `{"command": "stop"}` | stop at once |
| `{"command": "ping"}` | keep the connection alive; send one every second |

Replies look like `{"seq": 1, "status": "started", "reason": "ok"}`, with
`status` one of `started`, `done`, `rejected`, `stopped` or `stop_failed`.

## Change the movements

Edit `poses` (degrees for joints 1 to 6) and `sequences` in `arm_config.json`,
then restart the server. Check every pose by hand on your own arm first.
