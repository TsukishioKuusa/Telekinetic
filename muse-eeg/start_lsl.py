"""Muse 2 only. Preserve MuseLSL decoding and raw LSL output, align by packet ID."""
from pathlib import Path
import subprocess
import sys
import argparse
import numpy as np
import pylsl
from muselsl.muse import Muse
from muselsl import backends
from bleak import BleakScanner
from muselsl.lsl_outlet import build_outlet

FS = 256

class AlignedMuse(Muse):
    def start(self):
        self.expected = self.anchor = None
        self.blocks = {}
        self.lost = np.zeros(4, int)
        self.duplicates = self.stale = self.resync = 0
        super().start()

    def _handle_eeg(self, handle, packet):
        if handle not in (32,35,38,41,44) or len(packet)!=20:
            return
        seq, data = self._unpack_eeg_channel(packet)
        self.accept(seq, (handle-32)//3, data, self.time_func())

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
            if not all(i in group for i in range(4)) and delta < 2:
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
            self.last_timestamp = now
            self.expected = (self.expected+1) % 65536
            delta -= 1

def main():
    parser = argparse.ArgumentParser(description="Muse 2 EEG and signal quality")
    parser.add_argument("--name", help="Exact BLE device name if multiple headsets are nearby")
    parser.add_argument("--measure", action="store_true", help="Save a 30 second QC report")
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
    def publish(data, stamps):
        outlet.push_chunk(data.T.tolist(), stamps.tolist())
    muse = AlignedMuse(device['address'], callback_eeg=publish, backend='bleak',
                       preset=21, name=name, time_func=pylsl.local_clock)
    desc = next(d for d in muse.stream_descriptors() if d.name=='EEG')
    outlet = build_outlet(desc, device['address'])
    if not muse.connect(retries=1):
        raise SystemExit("Không kết nối được Muse.")
    try:
        muse.start()
        print('Streaming EEG', flush=True)
        child = subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('lsl_live.py')),
                                  'Muse'+device['address']])
        if args.measure:
            subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('compare_eeg.py')),
                               'Muse'+device['address']])
        last_keep_alive = pylsl.local_clock()
        while child.poll() is None:
            backends.sleep(.2)
            if pylsl.local_clock()-muse.last_timestamp>10:
                print('Không có gói EEG trong 10 giây.',flush=True)
                break
            # Like MuseLSL's own recorder: without 'k' the headband can stop streaming.
            if pylsl.local_clock()-last_keep_alive>10:
                last_keep_alive = pylsl.local_clock()
                muse.keep_alive()
        if child.poll() is None:
            child.terminate()  # close the graph window once the stream is gone
        print('Missing channel packets:',muse.lost,'late:',muse.stale,'duplicates:',muse.duplicates,'resync:',muse.resync)
    finally:
        try: muse.stop()
        finally: muse.disconnect()

if __name__=='__main__':
    main()
