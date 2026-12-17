"""Minimal real-time data pattern: a producer thread and a consumer loop.

The producer stands in for a sensor (later: the Muse 2). It generates a random
number every 0.1 s and puts it on a thread-safe queue. The main loop drains the
queue and prints what arrived during each second.

Run:  python examples/realtime_basics.py      (Ctrl+C to stop)
"""

import queue
import random
import threading
import time

RATE_HZ = 10  # how many numbers the "sensor" produces per second


def producer(out: queue.Queue, stop: threading.Event) -> None:
    next_tick = time.monotonic()
    while not stop.is_set():
        out.put((time.monotonic(), random.random()))
        next_tick += 1.0 / RATE_HZ
        time.sleep(max(0.0, next_tick - time.monotonic()))


def main() -> None:
    data: queue.Queue = queue.Queue()
    stop = threading.Event()
    threading.Thread(target=producer, args=(data, stop), daemon=True).start()

    started = time.monotonic()
    try:
        while True:
            time.sleep(1.0)  # do one unit of work per second
            batch = []
            while True:  # take everything that arrived since last time
                try:
                    batch.append(data.get_nowait())
                except queue.Empty:
                    break
            values = [value for _, value in batch]
            elapsed = time.monotonic() - started
            mean = sum(values) / len(values) if values else float("nan")
            print(f"t={elapsed:5.1f}s  received={len(values):2d}  mean={mean:.3f}  "
                  f"latest={values[-1] if values else float('nan'):.3f}")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
