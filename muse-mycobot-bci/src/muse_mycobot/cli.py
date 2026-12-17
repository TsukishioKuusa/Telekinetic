import argparse
import time
import tomllib
from pathlib import Path

from muse_mycobot.acquisition.live import RandomEEGSource, WindowAssembler
from muse_mycobot.acquisition.replay import ReplayError, read_windows
from muse_mycobot.control.dry_run import DryRunLogger
from muse_mycobot.control.gate import MotionGate
from muse_mycobot.control.sequence import DryRunArm, Pose, PoseVerifier, SequenceRunner
from muse_mycobot.control.two_key import Action, Confirmation, KeyEvent, TwoKeyGate
from muse_mycobot.decoding.clench import JawClenchDetector
from muse_mycobot.decoding.decoder import AlphaDecoder


class ReplayClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def load_config(config_path: str) -> dict:
    with Path(config_path).open("rb") as stream:
        return tomllib.load(stream)


def build_gate(config: dict) -> MotionGate:
    gate_config = config["gate"]
    return MotionGate(
        freshness_timeout_s=gate_config["freshness_timeout_s"],
        cooldown_s=gate_config["cooldown_s"],
        score_threshold=config["decoder"]["score_threshold"],
    )


def build_runner(config: dict, robot: str) -> SequenceRunner:
    robot_config = config["robot"]
    if robot == "mycobot":
        from muse_mycobot.control.mycobot280pi import MyCobot280PiAdapter

        backend = MyCobot280PiAdapter(robot_config["port"], robot_config["baudrate"])
    else:
        backend = DryRunArm()
    verifier = PoseVerifier(
        joint_min_deg=robot_config["joint_min_deg"],
        joint_max_deg=robot_config["joint_max_deg"],
        max_speed=robot_config["max_speed"],
        max_step_deg=robot_config["max_step_deg"],
    )
    poses = {
        name: Pose(name, tuple(float(a) for a in angles))
        for name, angles in robot_config["poses"].items()
    }
    return SequenceRunner(
        backend,
        verifier,
        poses,
        speed=robot_config["speed"],
        step_timeout_s=robot_config["step_timeout_s"],
    )


def replay(config_path: str, input_path: str, arm_demo: bool) -> int:
    config = load_config(config_path)
    sample_rate = int(config["replay"]["sample_rate_hz"])
    clock = ReplayClock()
    decoder = AlphaDecoder(config["decoder"]["score_threshold"])
    gate = build_gate(config)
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


def build_detector(config: dict, sample_rate: int) -> JawClenchDetector:
    settings = dict(config["clench"])
    settings["band_hz"] = tuple(settings["band_hz"])
    return JawClenchDetector(sample_rate_hz=sample_rate, **settings)


def live(
    config_path: str,
    seconds: float,
    arm_demo: bool,
    robot: str | None,
    seed: int | None,
    condition: str | None = None,
) -> int:
    """Run the two-key pipeline on a real-time random EEG stream."""
    config = load_config(config_path)
    live_config = config["live"]
    key_config = config["two_key"]
    confirmation = Confirmation(condition or key_config["condition"])
    sample_rate = int(config["replay"]["sample_rate_hz"])
    decoder = AlphaDecoder(config["decoder"]["score_threshold"])
    gate = TwoKeyGate(build_gate(config), confirmation, key_config["confirm_window_s"])
    detector = build_detector(config, sample_rate)
    runner = build_runner(config, robot) if robot else None
    chain = config["sequence"]["demo"]
    if runner:
        runner.resolve(chain)
    if arm_demo:
        gate.motion_gate.arm_demo()

    session_start = time.monotonic()

    def clock() -> float:
        return time.monotonic() - session_start

    def handle(events: list[KeyEvent]) -> None:
        for event in events:
            line = f"  -> {event.stage} reason={event.reason}"
            if event.stage == "SELECTED":
                line += f" until t={gate.deadline:.2f}s"
            print(line)
            if not runner:
                continue
            if event.action == Action.STOP:
                runner.abort()
            elif event.action == Action.RUN and not runner.start(chain):
                print("  -> sequence busy: request ignored")

    source = RandomEEGSource(
        sample_rate_hz=sample_rate,
        chunk_size=live_config["chunk_size"],
        alpha_probability=live_config["alpha_probability"],
        user_confirms=confirmation.value,
        confirm_probability=live_config["confirm_probability"],
        spontaneous_clench_probability=live_config["spontaneous_clench_probability"],
        seed=seed,
        clock=clock,
    )
    assembler = WindowAssembler(sample_rate)
    print(f"live: random EEG source, condition={confirmation.value}, "
          f"{seconds:g}s, Ctrl+C to stop")
    source.start()
    try:
        while clock() < seconds:
            chunk = source.read(live_config["read_timeout_s"])
            if chunk is None:
                handle(gate.check_timeout(clock()))
                continue
            for window in assembler.push(chunk):
                decoded = decoder.decode(window)
                events = gate.on_window(decoded, clock())
                verdict = gate.last_result
                print(f"t={window.end_time_s:5.2f}s intent={decoded.intent.value} "
                      f"score={decoded.score:.3f} gate={verdict.decision.value}"
                      f"/{verdict.reason}" if verdict else "")
                handle(events)
            for onset in detector.push(chunk):
                print(f"t={onset:5.2f}s jaw clench detected")
                handle(gate.on_clench(onset, clock()))
            handle(gate.check_timeout(clock()))
    except KeyboardInterrupt:
        print("manual stop")
        handle(gate.manual_stop())
    finally:
        source.stop()
        if runner:
            runner.join()
    return 0


def sequence(config_path: str, robot: str, name: str) -> int:
    """Run a pose chain directly, with no EEG: use this for supervised bring-up."""
    config = load_config(config_path)
    runner = build_runner(config, robot)
    chain = config["sequence"][name]
    try:
        outcome = runner.run(chain)
    except KeyboardInterrupt:
        runner.abort()
        print("manual stop")
        return 1
    return 0 if outcome == "completed" else 1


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

    live_parser = commands.add_parser("live", help="decode a real-time random EEG stream")
    live_parser.add_argument("--config", required=True)
    live_parser.add_argument("--seconds", type=float, default=30.0)
    live_parser.add_argument("--seed", type=int, default=None)
    live_parser.add_argument("--arm-demo", action="store_true",
                             help="let the gate accept requests")
    live_parser.add_argument(
        "--robot",
        choices=["dry-run", "mycobot"],
        default=None,
        help="run the configured pose chain when a request is confirmed",
    )
    live_parser.add_argument(
        "--condition",
        choices=[c.value for c in Confirmation],
        default=None,
        help="confirmation for key 2: none (A), neural (B) or clench (C); default from config",
    )

    sequence_parser = commands.add_parser(
        "sequence", help="run a pose chain without EEG (supervised bring-up)"
    )
    sequence_parser.add_argument("--config", required=True)
    sequence_parser.add_argument("--robot", choices=["dry-run", "mycobot"], default="dry-run")
    sequence_parser.add_argument("--name", default="demo", help="chain name under [sequence]")

    args = parser.parse_args(argv)
    try:
        if args.command == "live":
            return live(args.config, args.seconds, args.arm_demo, args.robot, args.seed,
                        args.condition)
        if args.command == "sequence":
            return sequence(args.config, args.robot, args.name)
        return replay(args.config, args.input, args.arm_demo)
    except (OSError, KeyError, ValueError, RuntimeError, ReplayError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
