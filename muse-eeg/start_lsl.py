"""Muse 2 only. Preserve MuseLSL decoding and raw LSL output, align by packet ID."""
from pathlib import Path
import subprocess
import sys
import threading
import argparse
import numpy as np
import pylsl
from muselsl.muse import Muse
from muselsl import backends
from bleak import BleakScanner
from muselsl.lsl_outlet import build_outlet

FS = 256
IMU_FS = 52

class AlignedMuse(Muse):
    aux = False  # --aux: also accept the extra electrode input (Right AUX)
    aux_packets = eeg_packets = 0

    def start(self):
        self.expected = self.anchor = None
        self.blocks = {}
        if not hasattr(self, 'lost'):  # counters survive reconnections
            self.lost = np.zeros(4, int)
            self.duplicates = self.stale = self.resync = self.reconnects = 0
        self.last_eeg = self.time_func()
        super().start()

    def _handle_eeg(self, handle, packet):
        if len(packet)!=20:
            return
        if handle in (32,35,38,41):
            channel = (handle-32)//3
            self.eeg_packets += 1
        elif handle == 44 or self.aux:  # only the 5 EEG inputs are subscribed to this callback
            channel = 4
        else:
            return
        seq, data = self._unpack_eeg_channel(packet)
        if channel == 4 and self.aux:
            self.aux_packets += 1
            self.aux_data = data if self.aux_packets == 1 else np.concatenate((self.aux_data, data))[-2*FS:]
        self.accept(seq, channel, data, self.time_func())

    def aux_report(self):
        """What the extra input sent so far, in words."""
        if not self.eeg_packets:
            return 'AUX: chưa kết luận được, vì 4 kênh chính cũng chưa gửi dữ liệu.'
        share = self.aux_packets / (self.eeg_packets/4)
        if share < .5:
            return (f'AUX: KHÔNG có dữ liệu (nhận {self.aux_packets} gói, 4 kênh chính '
                    f'{self.eeg_packets} gói). Đừng mua điện cực phụ vội.')
        flat = 'tín hiệu phẳng' if self.aux_data.std() < .5 else f'dao động {self.aux_data.std():.0f} µV'
        return (f'AUX: CÓ dữ liệu ({share:.0%} so với một kênh chính, {flat}). '
                'Chưa cắm điện cực thì đây chỉ là nhiễu, không phải sóng não.')

    def accept(self, seq, channel, data, now):
        if self.expected is None:
            self.expected = seq
        delta = (seq-self.expected) % 65536
        if delta >= 32768:
            self.stale += int(channel < 4)
            return
        if delta > 110:  # >5 s interruption, never fill a huge backlog
            self.blocks.clear()
            self.anchor = None
            self.resync += 1
            self.expected = seq
            delta = 0
        block = self.blocks.setdefault(seq, {})
        if channel in block:
            self.duplicates += 1
            return
        block[channel] = data
        # Wait at most two newer packet IDs for delayed electrodes.
        while True:
            group = self.blocks.get(self.expected, {})
            if not all(i in group for i in range(5 if self.aux_packets else 4)) and delta < 2:
                break
            self.blocks.pop(self.expected, None)
            values = np.full((5,12), np.nan)
            for key, samples in group.items():
                values[key] = samples
            self.lost += ~np.isfinite(values[:4,0])
            end = now - max(0,delta)*12/FS
            if self.anchor is None:
                self.anchor = end
            else:
                self.anchor += 12/FS
                self.anchor += np.clip((end-self.anchor)*.01, -.0001, .0001)
            self.callback_eeg(values, self.anchor + np.arange(-11,1)/FS)
            self.last_timestamp = self.last_eeg = now
            self.expected = (self.expected+1) % 65536
            delta -= 1

LINK_TIMEOUT_S = 3  # like MuseLSL's own stream: 3 s without data means the link is gone


def imu_chunk(samples, stamps):
    """muselsl gives (axis, sample) with one shared time stamp; spread it over the samples."""
    rows = np.asarray(samples, float).T
    return rows, stamps[-1] + np.arange(1 - len(rows), 1) / IMU_FS


def link_up(muse):
    client = getattr(getattr(muse, 'device', None), '_client', None)
    return client is not None and client.is_connected


def quietly(action):
    try:
        action()
    except Exception:
        pass  # the Bluetooth link is already gone


def reconnect(muse):
    """Connect to the same headband again and resume streaming."""
    quietly(muse.disconnect)
    try:
        if not muse.connect(retries=1):
            return False
        muse.start()
    except Exception as exc:
        print('Kết nối lại thất bại:', exc, flush=True)
        return False
    muse.last_timestamp = muse.last_eeg = pylsl.local_clock()
    muse.reconnects += 1
    return True


def supervise(muse, running):
    """Keep the headband streaming while running() is true, reconnecting after drops.

    Bluetooth links to the Muse drop now and then. The outlet stays open, so the
    graph and any other reader keep going; the interruption shows as a gap in
    the time stamps.
    """
    last_keep_alive = pylsl.local_clock()
    while running():
        backends.sleep(.2)
        now = pylsl.local_clock()
        # last_eeg, not last_timestamp: ACC and GYRO packets also update the latter.
        if not link_up(muse) or now - muse.last_eeg > LINK_TIMEOUT_S:
            print('Mất kết nối Bluetooth với vòng, đang kết nối lại...', flush=True)
            while running() and not reconnect(muse):
                backends.sleep(2)
            if running():
                print('Đã kết nối lại, tiếp tục phát EEG.', flush=True)
            last_keep_alive = pylsl.local_clock()
            continue
        # Like MuseLSL's own recorder: without 'k' the headband can stop streaming.
        if now - last_keep_alive > 10:
            last_keep_alive = now
            quietly(muse.keep_alive)  # a failure is caught on the next pass


def main():
    parser = argparse.ArgumentParser(description="Muse 2 EEG and signal quality")
    parser.add_argument("--name", help="Exact BLE device name if multiple headsets are nearby")
    parser.add_argument("--measure", action="store_true", help="Save a 30 second QC report")
    parser.add_argument("--aux", action="store_true",
                        help="Test: ask the headband for its extra electrode input (preset 20)")
    args = parser.parse_args()
    print("Đang tìm Muse 2 qua Bluetooth...", flush=True)
    devices = backends._wait(BleakScanner.discover(timeout=10, return_adv=True))
    matches = []
    for dev, adv in devices.values():
        name = adv.local_name or dev.name or ""
        if (name == args.name if args.name else name.lower().startswith("muse-")):
            matches.append((dev, name))
    if not matches:
        raise SystemExit("Không thấy vòng. Bật Muse 2 và đóng các ứng dụng Muse khác.")
    if len(matches) != 1:
        raise SystemExit("Chọn một vòng bằng --name. Đã thấy " + ", ".join(n for _, n in matches))
    found, name = matches[0]
    device = {"address": found.address}
    outlets = {}
    def publish(kind, rows, stamps):
        outlets[kind].push_chunk(rows.tolist(), stamps.tolist())
    muse = AlignedMuse(device['address'], callback_eeg=lambda x, t: publish('EEG', x.T, t),
                       callback_acc=lambda x, t: publish('ACC', *imu_chunk(x, t)),
                       callback_gyro=lambda x, t: publish('GYRO', *imu_chunk(x, t)), backend='bleak',
                       preset=20 if args.aux else 21, name=name, time_func=pylsl.local_clock)
    outlets.update({d.name: build_outlet(d, device['address']) for d in muse.stream_descriptors()
                    if d.name in ('EEG', 'ACC', 'GYRO')})
    muse.aux = args.aux
    if not muse.connect(retries=1):
        raise SystemExit("Không kết nối được Muse.")
    child = None
    try:
        muse.start()
        print('Streaming EEG + ACC + GYRO', flush=True)
        child = subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('lsl_live.py')),
                                  'Muse'+device['address']])
        if args.measure:
            subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('compare_eeg.py')),
                               'Muse'+device['address']])
        if args.aux:
            for seconds in (10, 25):
                timer = threading.Timer(seconds, lambda: print(muse.aux_report(), flush=True))
                timer.daemon = True
                timer.start()
        supervise(muse, lambda: child.poll() is None)
        print('Missing channel packets:',muse.lost,'late:',muse.stale,'duplicates:',muse.duplicates,
              'resync:',muse.resync,'reconnects:',muse.reconnects)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
        quietly(muse.stop)
        quietly(muse.disconnect)

if __name__=='__main__':
    main()
