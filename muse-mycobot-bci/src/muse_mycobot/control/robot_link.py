"""Send commands from this computer to arm_server.py on the Pi.

Messages are JSON lines over one TCP connection; see pi/README.md. A ping goes
out every second, because the Pi stops the arm when it hears nothing for a few
seconds. Closing the connection also stops the arm.
"""

import json
import queue
import socket
import threading

FINAL = {"done", "stopped", "rejected"}


class DryRunLink:
    """Stands in for the Pi: prints commands, and each sequence ends at once."""

    alive = True

    def __init__(self, log=print):
        self.log = log
        self.sent: list[str] = []
        self._replies: list[dict] = []
        self._seq = 0

    def send(self, command: str) -> bool:
        self._seq += 1
        self.sent.append(command)
        self.log(f"  [dry-run arm] run {command}")
        self._replies.append({"seq": self._seq, "status": "done", "reason": "dry_run"})
        return True

    def stop(self) -> None:
        self.sent.append("stop")
        self.log("  [dry-run arm] stop")

    def replies(self) -> list[dict]:
        replies, self._replies = self._replies, []
        return replies

    def close(self) -> None:
        pass


class PiLink:
    def __init__(self, host: str, port: int = 8765, connect_timeout_s: float = 5.0,
                 ping_s: float = 1.0):
        self._socket = socket.create_connection((host, port), timeout=connect_timeout_s)
        self._socket.settimeout(None)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._replies: queue.Queue[dict] = queue.Queue()
        self._seq = 0
        self._running: int | None = None  # seq of a sequence still running on the Pi
        self.alive = True
        self.ping_s = ping_s
        threading.Thread(target=self._read, name="pi-replies", daemon=True).start()
        threading.Thread(target=self._ping, name="pi-ping", daemon=True).start()

    def _write(self, message: dict) -> None:
        try:
            with self._lock:
                self._socket.sendall(json.dumps(message).encode("utf-8") + b"\n")
        except OSError:
            self.alive = False

    def _read(self) -> None:
        try:
            for line in self._socket.makefile(encoding="utf-8"):
                try:
                    reply = json.loads(line)
                except ValueError:
                    continue
                if isinstance(reply, dict):
                    if reply.get("seq") == self._running and reply.get("status") in FINAL:
                        self._running = None
                    self._replies.put(reply)
        except (OSError, ValueError):
            pass
        self.alive = False

    def _ping(self) -> None:
        while not self._closed.wait(self.ping_s):
            self._write({"command": "ping"})

    def send(self, command: str) -> bool:
        """Start a sequence; return False if the previous one is still running."""
        if self._running is not None:
            return False
        self._seq += 1
        self._running = self._seq
        self._write({"seq": self._seq, "command": command})
        return True

    def stop(self) -> None:
        self._write({"command": "stop"})

    def replies(self) -> list[dict]:
        replies = []
        while True:
            try:
                replies.append(self._replies.get_nowait())
            except queue.Empty:
                return replies

    def close(self) -> None:
        self._closed.set()
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._socket.close()
