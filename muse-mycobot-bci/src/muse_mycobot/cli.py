import argparse
import math
import tomllib
from pathlib import Path

from muse_mycobot.acquisition.replay import ReplayError, read_windows
from muse_mycobot.acquisition.stream import LSLSource
from muse_mycobot.calibration import calibrate
from muse_mycobot.control.dry_run import DryRunLogger
from muse_mycobot.control.gate import MotionGate
from muse_mycobot.control.robot_link import DryRunLink, PiLink
from muse_mycobot.control.two_key import Condition, TwoKeyGate
from muse_mycobot.decoding.clench import ClenchDetector
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.session import EventLog, default_log_path, run_session


class ReplayClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def load_config(config_path: str) -> dict:
    with Path(config_path).open("rb") as stream:
        return tomllib.load(stream)


def build_gate(config: dict, threshold: float) -> MotionGate:
    gate_config = config["gate"]
    return MotionGate(
        freshness_timeout_s=gate_config["freshness_timeout_s"],
        cooldown_s=gate_config["cooldown_s"],
        score_threshold=threshold,
    )


def build_detector(config: dict) -> ClenchDetector:
    return ClenchDetector(sample_rate_hz=int(config["replay"]["sample_rate_hz"]),
                          **config["clench"])


def build_source(config: dict, source_id: str | None) -> LSLSource:
    return LSLSource(source_id, int(config["replay"]["sample_rate_hz"]),
                     config["lsl"]["resolve_timeout_s"])


def replay(config_path: str, input_path: str, arm_demo: bool) -> int:
    config = load_config(config_path)
    sample_rate = int(config["replay"]["sample_rate_hz"])
    clock = ReplayClock()
    decoder = AlphaDecoder(config["decoder"]["score_threshold"])
    gate = build_gate(config, config["decoder"]["score_threshold"])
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


def run(args, source=None, link=None) -> int:
    """Live two-key control from the muse-eeg LSL stream."""
    if args.robot == "pi" and args.threshold is None:
        raise ValueError("--robot pi needs your --threshold: run `muse-mycobot calibrate` first")
    if args.robot == "pi" and not args.pi_host:
        raise ValueError("--robot pi needs --pi-host, the Pi's Tailscale IP")
    config = load_config(args.config)
    threshold = (args.threshold if args.threshold is not None
                 else config["decoder"]["score_threshold"])
    key_config = config["two_key"]
    condition = Condition(args.condition or key_config["condition"])
    gate = build_gate(config, threshold)
    if args.arm:
        gate.arm_demo()
    two_key = TwoKeyGate(gate, condition, key_config["confirm_window_s"])
    detector = build_detector(config)
    source = source or build_source(config, args.lsl_source)
    if link is None:
        port = args.pi_port or config["pi"]["port"]
        link = PiLink(args.pi_host, port) if args.robot == "pi" else DryRunLink()
    path = None if args.no_log else Path(args.log or default_log_path(condition.value))
    events = EventLog(path)
    print(f"condition={condition.value} ({'ABC'[list(Condition).index(condition)]}) "
          f"T={key_config['confirm_window_s']:g}s threshold={threshold:.3f} "
          f"robot={args.robot} armed={'yes' if args.arm else 'no (add --arm to allow motion)'}")
    if path:
        print(f"event log: {path}")
    print("Keep the jaw relaxed for the first few seconds. Ctrl+C stops the arm.")
    run_session(source, two_key, AlphaDecoder(threshold), detector, link,
                key_config["command"], args.seconds, events,
                int(config["replay"]["sample_rate_hz"]), config["lsl"]["read_timeout_s"])
    return 0


def run_calibration(args, source=None) -> int:
    config = load_config(args.config)
    source = source or build_source(config, args.lsl_source)
    try:
        calibrate(source, build_detector(config), int(config["replay"]["sample_rate_hz"]),
                  args.seconds, Path(args.output))
    except KeyboardInterrupt:
        print("calibration cancelled")
        return 1
    return 0


def threshold_value(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return value


def phase_seconds(text: str) -> int:
    value = int(text)
    if value < 10:
        raise argparse.ArgumentTypeError("must be at least 10")
    return value


def build_parser() -> argparse.ArgumentParser:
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

    run_parser = commands.add_parser(
        "run", help="control the arm with the live muse-eeg stream (two-key gate)")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--condition", choices=[c.value for c in Condition],
                            help="none (A), neural (B) or clench (C); default from config")
    run_parser.add_argument("--threshold", type=threshold_value,
                            help="alpha threshold from `calibrate`")
    run_parser.add_argument("--robot", choices=["dry-run", "pi"], default="dry-run")
    run_parser.add_argument("--pi-host", help="the Pi's address, e.g. its Tailscale IP")
    run_parser.add_argument("--pi-port", type=int, help="default from [pi] in the config")
    run_parser.add_argument("--arm", action="store_true",
                            help="allow motion; without it every request is blocked")
    run_parser.add_argument("--seconds", type=float, default=300.0)
    run_parser.add_argument("--lsl-source", help="LSL source_id, if several streams exist")
    run_parser.add_argument("--log", help="event log path; default logs/session-*.jsonl")
    run_parser.add_argument("--no-log", action="store_true", help="do not write an event log")

    calibrate_parser = commands.add_parser(
        "calibrate", help="eyes open/closed and jaw clenches: suggest a threshold")
    calibrate_parser.add_argument("--config", required=True)
    calibrate_parser.add_argument("--seconds", type=phase_seconds, default=30,
                                  help="length of each eyes phase, at least 10")
    calibrate_parser.add_argument("--output", default="data/calibration")
    calibrate_parser.add_argument("--lsl-source")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run(args)
        if args.command == "calibrate":
            return run_calibration(args)
        return replay(args.config, args.input, args.arm_demo)
    except (OSError, KeyError, ValueError, RuntimeError, ReplayError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
