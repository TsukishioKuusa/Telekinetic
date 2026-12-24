"""Audible cue for a wearer with closed eyes.

The terminal bell ("\\a") is often muted (VS Code's terminal mutes it by
default), so on macOS a system sound is played through the speakers as well.
It only plays when output goes to a terminal, so tests and logs stay silent.
"""

import shutil
import subprocess
import sys

MAC_SOUND = "/System/Library/Sounds/Glass.aiff"


def beep() -> None:
    if not sys.stdout.isatty():
        return
    player = shutil.which("afplay") if sys.platform == "darwin" else None
    if player is None:
        return
    try:
        subprocess.Popen([player, MAC_SOUND], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    except OSError:
        pass
