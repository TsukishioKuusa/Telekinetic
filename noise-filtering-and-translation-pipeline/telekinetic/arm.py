"""Laptop side of the arm. Only confirmed commands arrive here."""
import json
import queue
import socket
import threading


class PrintArm:
    """No robot connected: show what would happen."""

    def __init__(self, actions):
        self.actions = actions

    def act(self, label):
        print(f"    [chưa nối tay máy] sẽ thực hiện {self.actions[label]}", flush=True)

    def stop(self):
        pass

    close = stop


class RemoteArm:
    """Client of pi/arm_server.py. Works in its own thread so the EEG loop never waits."""

    def __init__(self, actions, host, token, port=9100, on_result=None):
        self.actions = actions
        self.on_result = on_result or (lambda name, status: print(f"    [tay máy] {name}: {status}", flush=True))
        self.sock = socket.create_connection((host, port), timeout=5)
        self.sock.settimeout(4)
        self.lines = self.sock.makefile("r", encoding="utf-8")
        if self._ask(op="hello", token=token).get("status") != "ok":
            raise RuntimeError("Tay máy từ chối: sai mã --arm-token.")
        self.jobs = queue.Queue(maxsize=1)
        self.closing = threading.Event()
        self.failed = None
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _ask(self, **message):
        self.sock.sendall((json.dumps(message) + "\n").encode())
        line = self.lines.readline()
        if not line:
            raise ConnectionError("tay máy đã ngắt kết nối")
        return json.loads(line)

    def _work(self):
        try:
            while not self.closing.is_set():
                try:
                    job = self.jobs.get(timeout=0.4)
                except queue.Empty:
                    job = None
                if job == "stop":
                    self._ask(op="stop")
                    continue
                nonce = self._ask(op="ping").get("nonce")
                if job:
                    self.on_result(job, self._ask(op="act", action=job, nonce=nonce).get("status"))
        except (OSError, ValueError) as error:
            self.failed = str(error)
            self.on_result("kết nối", f"MẤT ({error}); tay máy tự dừng, hãy chạy lại")

    def _put(self, job):
        if self.failed:
            self.on_result(job, "bỏ qua, đã mất kết nối")
            return
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            self.on_result(job, "bỏ qua, tay máy đang bận")

    def act(self, label):
        self._put(self.actions[label])

    def stop(self):
        while not self.jobs.empty():  # a waiting move must not run after a stop
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self._put("stop")

    def close(self):
        self.closing.set()
        self.thread.join(2)
        self.sock.close()  # the Pi stops the arm when the link closes
