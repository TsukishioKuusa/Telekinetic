"""Step 1: does the tiny encoder run on Muse data, with 8 s and 2 s windows, and how fast?"""

import sys
import time

import torch

from muse_raw import load
from universal_brain import load_encoder, load_processor

csv = sys.argv[1]
size = sys.argv[2] if len(sys.argv) > 2 else "tiny"
raw, t, cues = load(csv)
print(f"recording {t[-1]:.1f}s, channels {raw.ch_names}")

t0 = time.time()
processor = load_processor(size, device="eeg")
encoder = load_encoder(size, device="eeg", progress=False).eval()
print(f"loaded {size} in {time.time() - t0:.1f}s; "
      f"{sum(p.numel() for p in encoder.parameters()) / 1e6:.1f}M parameters")

for duration in (8.0, 2.0, 1.0):
    starts = [10.0, 20.0, 30.0]
    t0 = time.time()
    inputs = processor(raw, starts=starts, duration=duration)
    t_proc = time.time() - t0
    print(f"\n{duration:g}s windows: x {tuple(inputs['x'].shape)}, "
          f"positions {tuple(inputs['channel_positions'].shape)}, "
          f"x range {inputs['x'].min():.2f}..{inputs['x'].max():.2f}, "
          f"processor {t_proc:.2f}s")
    try:
        with torch.no_grad():
            encoder(**inputs)  # warm-up
            t0 = time.time()
            tokens = encoder(**inputs)
            t_enc = (time.time() - t0) / len(starts)
        print(f"  tokens {tuple(tokens.shape)}, encode {t_enc * 1000:.0f} ms per window, "
              f"finite={bool(torch.isfinite(tokens).all())}")
    except Exception as exc:  # report and continue with the other durations
        print(f"  encoder failed: {type(exc).__name__}: {exc}")
