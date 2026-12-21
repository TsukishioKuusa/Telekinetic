"""Type commands by hand to test arm_server.py, in place of the real sender."""

import argparse
import json
import socket
import sys
import threading


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    connection = socket.create_connection((args.host, args.port), timeout=5)
    connection.settimeout(None)
    lock = threading.Lock()
    finished = threading.Event()

    def send(message):
        with lock:
            connection.sendall(json.dumps(message).encode("utf-8") + b"\n")

    def keep_alive():
        while not finished.wait(1.0):
            try:
                send({"command": "ping"})
            except OSError:
                return

    def show_replies():
        try:
            for line in connection.makefile(encoding="utf-8"):
                print("  " + line.strip(), flush=True)
        except OSError:
            pass
        if not finished.is_set():
            print("server closed the connection, press Enter to exit", flush=True)
            finished.set()

    threading.Thread(target=keep_alive, daemon=True).start()
    threading.Thread(target=show_replies, daemon=True).start()
    print("Type: left, right, home, stop. Optional confidence: left 0.5. Type quit to exit.")
    seq = 0
    try:
        for line in sys.stdin:
            words = line.split()
            if finished.is_set() or words == ["quit"]:
                break
            if not words:
                continue
            try:
                confidence = float(words[1]) if len(words) > 1 else 1.0
            except ValueError:
                print("confidence must be a number")
                continue
            seq += 1
            send({"seq": seq, "command": words[0], "confidence": confidence})
    except (KeyboardInterrupt, OSError):
        pass
    finished.set()
    connection.close()


if __name__ == "__main__":
    main()
