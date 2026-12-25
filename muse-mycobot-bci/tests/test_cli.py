import sys
from pathlib import Path

import pytest
from synthetic import FakeSource, make_stream

from muse_mycobot.cli import build_parser, main, run
from muse_mycobot.control.robot_link import DryRunLink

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


@pytest.mark.parametrize("extra, message", [
    (["--robot", "pi", "--pi-host", "100.64.0.130"], "--threshold"),
    (["--robot", "pi", "--threshold", "0.5"], "--pi-host"),
])
def test_real_arm_needs_a_calibrated_threshold_and_a_host(capsys, extra, message):
    with pytest.raises(SystemExit):
        main(["run", "--config", str(CONFIG), *extra])
    assert message in capsys.readouterr().err


def test_run_drives_the_dry_run_arm_from_a_stream(capsys, tmp_path):
    times, samples = make_stream(10, alpha=((5, 6),), clench=(6.5,))
    args = build_parser().parse_args(
        ["run", "--config", str(CONFIG), "--arm", "--seconds", "12",
         "--log", str(tmp_path / "log.jsonl")])
    link = DryRunLink()
    assert run(args, source=FakeSource(times, samples), link=link) == 0
    assert link.sent == ["demo"]
    output = capsys.readouterr().out
    assert "condition=clench (C)" in output and "condition_c_jaw_clench" in output and "only if you meant" in output
    assert "pylsl" not in sys.modules and "pymycobot" not in sys.modules


def test_run_without_arm_is_practice_and_never_sends(capsys, tmp_path):
    times, samples = make_stream(10, alpha=((5, 6),), clench=(6.5,))
    args = build_parser().parse_args(
        ["run", "--config", str(CONFIG), "--seconds", "12", "--log", str(tmp_path / "log.jsonl")])
    link = DryRunLink()
    assert run(args, source=FakeSource(times, samples), link=link) == 0
    assert link.sent == []
    output = capsys.readouterr().out
    assert "PRACTICE MODE" in output and "SELECTED" in output and "would run demo" in output


def test_combo_condition_picks_the_command_from_the_gestures(capsys, tmp_path):
    times, samples = make_stream(12, alpha=((5, 6),), clench=(6.5,))
    args = build_parser().parse_args(
        ["run", "--config", str(CONFIG), "--condition", "combo", "--arm", "--seconds", "12",
         "--log", str(tmp_path / "log.jsonl")])
    link = DryRunLink()
    assert run(args, source=FakeSource(times, samples), link=link) == 0
    assert link.sent == ["demo"]  # one clench: "C" -> demo
    output = capsys.readouterr().out
    assert "COMBOS after the beep" in output and "combo so far: C" in output
    assert "RUN combo C" in output
