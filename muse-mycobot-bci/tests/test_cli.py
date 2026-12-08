import sys
from pathlib import Path

from muse_mycobot.cli import main

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "dry_run.toml"
FIXTURE = ROOT / "tests" / "fixtures" / "synthetic_eeg.csv"


def test_cli_runs_without_loading_hardware_sdks(capsys):
    assert main(["replay", "--config", str(CONFIG), "--input", str(FIXTURE)]) == 0
    output = capsys.readouterr().out
    assert "decision=BLOCKED reason=demo_not_armed" in output
    assert "brainflow" not in sys.modules
    assert "pymycobot" not in sys.modules


def test_cli_demo_arm_only_accepts_symbolic_pose(capsys):
    assert main(
        ["replay", "--config", str(CONFIG), "--input", str(FIXTURE), "--arm-demo"]
    ) == 0
    output = capsys.readouterr().out
    assert "decision=ACCEPTED" in output
    assert "pose=DEMO_POSE" in output
