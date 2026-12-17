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


def test_cli_live_runs_pose_chain_on_dry_run_arm(capsys):
    args = ["live", "--config", str(CONFIG), "--seconds", "3", "--seed", "0"]
    for condition in ("none", "neural", "clench"):
        assert main([*args, "--arm-demo", "--robot", "dry-run", "--condition", condition]) == 0
        output = capsys.readouterr().out
        assert f"condition={condition}" in output
        assert output.count("score=") >= 2
    assert "pymycobot" not in sys.modules


def test_cli_sequence_dry_run(capsys):
    assert main(["sequence", "--config", str(CONFIG)]) == 0
    output = capsys.readouterr().out
    assert "sequence completed" in output
    assert "pymycobot" not in sys.modules


def test_cli_demo_arm_only_accepts_symbolic_pose(capsys):
    assert main(
        ["replay", "--config", str(CONFIG), "--input", str(FIXTURE), "--arm-demo"]
    ) == 0
    output = capsys.readouterr().out
    assert "decision=ACCEPTED" in output
    assert "pose=DEMO_POSE" in output
