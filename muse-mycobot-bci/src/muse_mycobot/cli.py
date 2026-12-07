import argparse
import tomllib
from pathlib import Path

from muse_mycobot.acquisition.replay import ReplayError, read_windows
from muse_mycobot.control.dry_run import DryRunLogger
from muse_mycobot.control.gate import MotionGate
from muse_mycobot.decoding.decoder import AlphaDecoder


class ReplayClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def replay(config_path: str, input_path: str, arm_demo: bool) -> int:
    with Path(config_path).open("rb") as stream:
        config = tomllib.load(stream)
    sample_rate = int(config["replay"]["sample_rate_hz"])
    clock = ReplayClock()
    decoder = AlphaDecoder(config["decoder"]["score_threshold"])
    gate_config = config["gate"]
    gate = MotionGate(
        freshness_timeout_s=gate_config["freshness_timeout_s"],
        cooldown_s=gate_config["cooldown_s"],
        score_threshold=config["decoder"]["score_threshold"],
    )
    logger = DryRunLogger(config["dry_run"]["demo_pose"])
    if arm_demo:
        gate.arm_demo()

    for window in read_windows(
        input_path,
        sample_rate_hz=sample_rate,
        timeout_s=config["replay"]["timeout_s"],
        clock=clock,
    ):
        clock.now = window.end_time_s
        decoded = decoder.decode(window)
        for decision in gate.process(decoded, clock()):
            print(logger.log(decoded, decision))
    for decision in gate.check_timeout(clock()):
        print(
            f"intent={decision.intent.value} decision={decision.decision.value} "
            f"reason={decision.reason}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="muse-mycobot")
    commands = parser.add_subparsers(dest="command", required=True)
    replay_parser = commands.add_parser("replay", help="decode a timestamped CSV replay")
    replay_parser.add_argument("--config", required=True)
    replay_parser.add_argument("--input", required=True)
    replay_parser.add_argument(
        "--arm-demo",
        action="store_true",
        help="explicitly permit the symbolic demo pose in dry-run output",
    )
    args = parser.parse_args(argv)
    try:
        return replay(args.config, args.input, args.arm_demo)
    except (OSError, KeyError, ValueError, ReplayError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
