"""Muse 2 noise filtering and intent translation pipeline."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FS = 256
IMU_FS = 52
WINDOW = 256
CHANNELS = ("TP9", "AF7", "AF8", "TP10")
TEMPORAL = (0, 3)  # TP9, TP10: next to the jaw muscles


def load_config(path=None):
    with open(path or ROOT / "config.toml", "rb") as stream:
        return tomllib.load(stream)
