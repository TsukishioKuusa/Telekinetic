# Arm receiver for the myCobot 280 Pi

`arm_server.py` runs on the Pi, receives commands over TCP and moves the arm.
It has not yet been run on a real arm.

## Message format (for the sending side)

Open one TCP connection to port 8765 and keep it open. Send one JSON object per
line, UTF-8, ending in a newline:

```json
{"seq": 12, "command": "left", "confidence": 0.91}
```

| Field | Meaning |
|---|---|
| `seq` | whole number, higher than the previous one on this connection |
| `command` | a name from `arm_config.json`, or `stop` |
| `confidence` | 0 to 1; below `min_confidence` (0.7) is rejected |

- `{"command": "stop"}` stops the arm at once and needs no other field.
- Send `{"command": "ping"}` every second. After 3 seconds without any message
  the Pi stops the arm and closes the connection. Closing the connection also
  stops the arm, so wait for `done` before closing.
- Commands sent while the arm is moving are rejected as `busy`, not queued.

Each command gets a reply such as `{"seq": 12, "status": "started", "reason": "ok"}`.
`status` is `started`, `done`, `rejected` or `stopped`.

## Run

On the Pi, without moving the arm first:

```sh
python3 arm_server.py --host <PI_TAILSCALE_IP>
python3 arm_server.py --host <PI_TAILSCALE_IP> --robot mycobot
```

From another computer, type commands by hand:

```sh
python3 send_commands.py <PI_TAILSCALE_IP>
```

Anyone who can reach that address can move the arm: there is no password.
Keep someone next to the arm, ready to cut its power.

## Choose the movements

Edit `commands` in `arm_config.json` and restart. Values are degrees for joints
1 to 6. `move_by` is relative to the current position, `move_to` is absolute.
Check the joint limits and directions on your own arm.
