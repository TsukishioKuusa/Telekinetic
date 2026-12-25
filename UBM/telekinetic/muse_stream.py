"""Muse 2 over Bluetooth -> LSL streams EEG (256 Hz), ACC and GYRO (52 Hz).

Reuses the packet alignment of ../muse-eeg/start_lsl.py. Reconnects by itself.
"""
import sys
import threading

import numpy as np

from . import IMU_FS, ROOT


def _load_muse():
    folder = ROOT.parent / "muse-eeg"
    if not (folder / "start_lsl.py").exists():
        raise SystemExit(f"Không tìm thấy {folder}\\start_lsl.py")
    sys.path.append(str(folder))
    from start_lsl import AlignedMuse
    return AlignedMuse


def _find(name):
    from bleak import BleakScanner
    from bleak.exc import BleakError
    from muselsl import backends
    print("Đang tìm Muse 2 qua Bluetooth...", flush=True)
    try:
        devices = backends._wait(BleakScanner.discover(timeout=8, return_adv=True))
    except (BleakError, OSError) as error:
        print(f"Không quét được Bluetooth, hãy bật Bluetooth trên máy tính. ({error})", flush=True)
        return None
    found = []
    for device, adv in devices.values():
        label = adv.local_name or device.name or ""
        if label == name if name else label.lower().startswith("muse-"):
            found.append((device.address, label))
    if len(found) > 1:
        raise SystemExit("Có nhiều vòng, hãy chọn bằng --name: " + ", ".join(n for _, n in found))
    return found[0] if found else None


def imu_chunk(samples, stamps):
    """muselsl gives (axis, sample) with one shared timestamp; spread it over the 3 samples."""
    rows = np.asarray(samples, float).T
    return rows, stamps[-1] + np.arange(1 - len(rows), 1) / IMU_FS


def stream(name=None, stop=None):
    """Run until `stop` is set or Ctrl+C."""
    import pylsl
    from muselsl import backends
    from muselsl.lsl_outlet import build_outlet
    AlignedMuse = _load_muse()
    stop = stop or threading.Event()
    outlets, address = {}, None

    def push(kind, rows, stamps):
        outlets[kind].push_chunk(np.asarray(rows).tolist(), np.asarray(stamps).tolist())

    def on_eeg(data, stamps):
        last["eeg"] = pylsl.local_clock()
        push("EEG", data.T, stamps)

    last = {"eeg": 0.0}
    while not stop.is_set():
        if address is None:
            found = _find(name)
            if found is None:
                print("Không thấy vòng. Bật Muse 2, đóng ứng dụng Muse trên điện thoại và cửa sổ MuseLSL.",
                      flush=True)
                stop.wait(2)
                continue
            address, name = found
        muse = AlignedMuse(address, callback_eeg=on_eeg,
                           callback_acc=lambda s, t: push("ACC", *imu_chunk(s, t)),
                           callback_gyro=lambda s, t: push("GYRO", *imu_chunk(s, t)),
                           backend="bleak", preset=21, name=name, time_func=pylsl.local_clock)
        if not outlets:
            outlets.update({d.name: build_outlet(d, address) for d in muse.stream_descriptors()
                            if d.name in ("EEG", "ACC", "GYRO")})
        connected = False
        try:
            connected = muse.connect(retries=1)
            if connected:
                muse.start()
                last["eeg"] = alive = pylsl.local_clock()
                print(f"Đang phát EEG + ACC + GYRO từ {name} (source_id Muse{address})", flush=True)
                while not stop.is_set():
                    backends.sleep(0.1)  # also runs the Bluetooth event loop
                    now = pylsl.local_clock()
                    if now - last["eeg"] > 5:
                        print("Mất EEG, đang kết nối lại...", flush=True)
                        break
                    if now - alive > 10:
                        alive = now
                        muse.keep_alive()
        except KeyboardInterrupt:
            stop.set()
        except Exception as error:  # Bluetooth stacks raise many types; always retry
            print(f"Lỗi Bluetooth: {error}. Đang kết nối lại...", flush=True)
        finally:
            if connected:
                for close in (muse.stop, muse.disconnect):
                    try:
                        close()
                    except Exception:
                        pass
        stop.wait(1)


def _wait_parent(stop):
    """Return when the parent closes the stdin pipe.

    On Windows a blocking read of stdin also blocks DLL loading in the other
    threads, which froze the Bluetooth imports, so the pipe is polled instead.
    """
    if sys.platform != "win32":
        sys.stdin.read()
        return
    import _winapi
    import msvcrt
    pipe = msvcrt.get_osfhandle(sys.stdin.fileno())
    try:
        while not stop.wait(0.3):
            _winapi.PeekNamedPipe(pipe, 0)
    except OSError:
        pass


def main(name=None, child=False):
    stop = threading.Event()
    if child:  # the parent closes our stdin when it exits, so the headband is released cleanly
        threading.Thread(target=lambda: (_wait_parent(stop), stop.set()), daemon=True).start()
    try:
        stream(name, stop)
    except KeyboardInterrupt:
        pass
