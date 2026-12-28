import argparse
import math
import tomllib
from pathlib import Path

from muse_mycobot.acquisition.replay import ReplayError, read_windows
from muse_mycobot.acquisition.hand import HandSource
from muse_mycobot.acquisition.imu import IMUSource
from muse_mycobot.acquisition.stream import LSLSource
from muse_mycobot.calibration import calibrate
from muse_mycobot.control.combo import ComboTracker
from muse_mycobot.decoding.blink import BlinkDetector
from muse_mycobot.recording import record
from muse_mycobot.control.arm_api_link import ArmApiLink
from muse_mycobot.control.dry_run import DryRunLogger
from muse_mycobot.control.gate import MotionGate
from muse_mycobot.control.hand_steering import HandSteering
from muse_mycobot.control.robot_link import DryRunLink, PiLink
from muse_mycobot.control.steering import HeadSteering
from muse_mycobot.control.two_key import Condition, TwoKeyGate
from muse_mycobot.decoding.clench import ClenchDetector
from muse_mycobot.decoding.decoder import AlphaDecoder
from muse_mycobot.drive import HandOnlyKey, NoEEG, run_drive
from muse_mycobot.face import FaceStateTracker, latest_calibration_threshold, watch_face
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
    if args.robot != "dry-run" and args.threshold is None:
        raise ValueError(f"--robot {args.robot} needs your --threshold: "
                         "run `muse-mycobot calibrate` first")
    if args.robot == "pi" and not args.pi_host:
        raise ValueError("--robot pi needs --pi-host, the Pi's Tailscale IP")
    config = load_config(args.config)
    threshold = (args.threshold if args.threshold is not None
                 else config["decoder"]["score_threshold"])
    key_config = config["two_key"]
    condition = Condition(args.condition or key_config["condition"])
    gate = build_gate(config, threshold)
    # The gate is always armed so both keys can be practised; without --arm a
    # confirmed command is printed and never sent (allow_motion below).
    gate.arm_demo()
    combo = config.get("combo", {})
    commands = combo.get("commands", {})
    two_key = TwoKeyGate(gate, condition, key_config["confirm_window_s"], commands,
                         ComboTracker(**combo.get("tracker", {})),
                         combo.get("max_s", 8.0))
    detector = build_detector(config)
    blinker = (BlinkDetector(int(config["replay"]["sample_rate_hz"]), **combo.get("blink", {}))
               if condition == Condition.COMBO else None)
    source = source or build_source(config, args.lsl_source)
    if link is None:
        if args.robot == "pi":
            link = PiLink(args.pi_host, args.pi_port or config["pi"]["port"])
        elif args.robot == "arm-api":
            api = config["arm_api"]
            wanted = set(commands.values()) if condition == Condition.COMBO else {
                key_config["command"]}
            missing = sorted(wanted - set(api["sequences"]))
            if missing:
                raise ValueError(f"[arm_api.sequences] has no {', '.join(missing)}")
            link = ArmApiLink(args.api_url or api["url"], api["sequences"])
        else:
            link = DryRunLink()
    path = None if args.no_log else Path(args.log or default_log_path(condition.value))
    events = EventLog(path)
    label = "ABC"[list(Condition).index(condition)] if condition != Condition.COMBO else "combo"
    print(f"condition={condition.value} ({label}) "
          f"T={key_config['confirm_window_s']:g}s threshold={threshold:.3f} "
          f"robot={args.robot} armed={'yes' if args.arm else 'no'}")
    if not args.arm:
        print("PRACTICE MODE: both keys and the beep work, but nothing is sent to the arm. "
              "Add --arm to move it.")
    if condition == Condition.COMBO:
        print("COMBOS after the beep (B = quick blinks, C = clench, H = clench held "
              f"{two_key.combo.hold_s:g}s+):")
        for name, command in commands.items():
            print(f"  {name:8s} -> {command}")
    if path:
        print(f"event log: {path}")
    print("Keep the jaw relaxed for the first few seconds. Ctrl+C stops the arm.")
    run_session(source, two_key, AlphaDecoder(threshold), detector, link,
                key_config["command"], args.seconds, events,
                int(config["replay"]["sample_rate_hz"]), config["lsl"]["read_timeout_s"],
                allow_motion=args.arm, blinker=blinker)
    return 0


def run_head_drive(args, source=None, imu=None, link=None) -> int:
    """Steer the arm by head tilt or a hand; practice only unless --arm is given."""
    if args.no_eeg and args.by != "hand":
        raise ValueError("--no-eeg works only with --by hand")
    if args.combo and (args.by != "hand" or args.no_eeg):
        raise ValueError("--combo works only with --by hand and the headband")
    if not args.no_eeg and args.threshold is None:
        raise ValueError("drive needs your --threshold: run `muse-mycobot calibrate` first")
    config = load_config(args.config)
    drive = config["drive"]
    by_hand = args.by == "hand"
    steering = (HandSteering(**drive["hand"]) if by_hand else HeadSteering(**drive["steering"]))
    imu = imu or (HandSource(args.camera, preview=not args.no_preview) if by_hand
                  else IMUSource())
    threshold = config["decoder"]["score_threshold"] if args.threshold is None else args.threshold
    gate = build_gate(config, threshold)
    gate.arm_demo()
    two_key = TwoKeyGate(gate, Condition.CLENCH, drive["hand_confirm_s"] if by_hand
                         else config["two_key"]["confirm_window_s"])
    api, blinker, combos, sequences = config["arm_api"], None, {}, {}
    if args.combo:
        combo = config["combo"]
        combos, sequences = combo["commands"], api["sequences"]
        missing = sorted(set(combos.values()) - set(sequences))
        if missing:
            raise ValueError(f"[arm_api.sequences] has no {', '.join(missing)}")
        two_key = TwoKeyGate(gate, Condition.COMBO, drive["hand_confirm_s"], combos,
                             ComboTracker(**combo["tracker"]), combo["max_s"],
                             retry_unknown=True)
        blinker = BlinkDetector(int(config["replay"]["sample_rate_hz"]), **combo["blink"])
        steering.texts = steering.texts | {
            "selected": "Mở mắt, rồi GIƠ bàn tay xòe để lái, HOẶC chớp/nghiến theo combo",
            "again": "nhắm mắt, nghe bíp rồi giơ bàn tay hoặc làm combo"}
    if args.arm and link is None:
        link = ArmApiLink(args.api_url or api["url"], sequences, poll_s=0.1,
                          step_timeout_s=60.0 if args.combo else 10.0)
    if args.no_eeg:
        source, two_key = NoEEG(), HandOnlyKey()
        steering.show_s = drive["hand_only_show_s"]  # no key 1, so ask for a longer sign
        steering.texts = steering.texts | {"again": "nắm tay lại rồi xòe ra"}
    source = source or build_source(config, args.lsl_source)
    path = None if args.no_log else Path(args.log or default_log_path("hand" if by_hand else "drive"))
    if args.no_eeg:
        print("LÁI BẰNG BÀN TAY, KHÔNG CẦN MUSE: giơ bàn tay xòe trước camera, giữ yên -> bíp -> lái.")
        print("Đưa tay trái/phải/lên/xuống. Nắm tay hoặc hạ tay để dừng, Ctrl+C để thoát.")
    elif by_hand:
        print("LÁI BẰNG BÀN TAY: nhắm mắt -> bíp -> mở mắt, giơ bàn tay xòe và giữ yên -> bíp -> lái.")
        print("Đưa tay trái/phải/lên/xuống. Nắm tay, hạ tay hoặc nghiến răng để dừng, Ctrl+C để thoát.")
        if combos:
            print("HOẶC sau tiếng bíp, KHÔNG giơ tay mà làm combo "
                  "(B3 = chớp nhanh 3 cái, C = nghiến ngắn, H = nghiến giữ 2 giây):")
            for name, command in combos.items():
                print(f"  {name:8s} -> {command}")
    else:
        print("LÁI BẰNG ĐẦU: nhắm mắt -> bíp -> nghiến 1 cái -> giữ đầu thẳng 1 giây -> bíp -> lái.")
        print("Nghiêng tai về vai (trái/phải), ngửa hoặc cúi. Nghiến 1 cái để dừng, Ctrl+C để thoát.")
    print("TAY SẼ CỬ ĐỘNG THẬT: phải có người đứng cạnh tay." if args.arm else
          "CHẾ ĐỘ TẬP: chỉ in hướng ra màn hình, không gửi gì tới tay.")
    if path:
        print(f"event log: {path}")
    if not args.no_eeg:
        print("Thả lỏng hàm trong vài giây đầu.")
    run_drive(source, imu, two_key, AlphaDecoder(threshold),
              build_detector(config), steering, link if args.arm else None, args.seconds,
              EventLog(path), drive["max_drive_s"], drive["level_timeout_s"],
              int(config["replay"]["sample_rate_hz"]), blinker=blinker)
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


def run_record(args, source=None) -> int:
    """Guided raw recording for offline work; never moves the arm."""
    config = load_config(args.config)
    source = source or build_source(config, args.lsl_source)
    try:
        record(source, Path(args.output))
    except KeyboardInterrupt:
        print("recording stopped early")
        return 1
    return 0


def run_face(args, source=None) -> int:
    """Show eyes open/closed and jaw clenches live; never moves the arm."""
    config = load_config(args.config)
    if args.threshold is not None:
        threshold, origin = args.threshold, "--threshold"
    else:
        found = latest_calibration_threshold(Path(args.calibration))
        if found is None:
            raise ValueError("no calibration found: run `muse-mycobot calibrate` first "
                             "or pass --threshold")
        threshold, origin = found[0], str(found[1])
    source = source or build_source(config, args.lsl_source)
    print(f"ngưỡng alpha {threshold:.3f} (từ {origin}); mắt đổi trạng thái sau "
          f"{args.confirm} giây liền nhau giống nhau")
    print("Giữ hàm thả lỏng vài giây đầu. Ctrl+C để dừng. Chương trình này không điều khiển tay.")
    log_path = Path(args.log) if args.log else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    watch_face(source, FaceStateTracker(threshold, args.confirm), build_detector(config),
               args.seconds, int(config["replay"]["sample_rate_hz"]),
               config["lsl"]["read_timeout_s"], log_path=log_path, verbose=args.verbose)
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
    run_parser.add_argument("--robot", choices=["dry-run", "pi", "arm-api"], default="dry-run",
                            help="pi: our arm_server.py; arm-api: Minh's API on the Pi")
    run_parser.add_argument("--api-url", help="arm API base URL; default from [arm_api]")
    run_parser.add_argument("--pi-host", help="the Pi's address, e.g. its Tailscale IP")
    run_parser.add_argument("--pi-port", type=int, help="default from [pi] in the config")
    run_parser.add_argument("--arm", action="store_true",
                            help="allow motion; without it the session is practice only")
    run_parser.add_argument("--seconds", type=float, default=300.0)
    run_parser.add_argument("--lsl-source", help="LSL source_id, if several streams exist")
    run_parser.add_argument("--log", help="event log path; default logs/session-*.jsonl")
    run_parser.add_argument("--no-log", action="store_true", help="do not write an event log")

    drive_parser = commands.add_parser(
        "drive", help="steer the arm by head tilt or a hand (practice only without --arm)")
    drive_parser.add_argument("--by", choices=["head", "hand"], default="head",
                              help="head: tilt; hand: open hand in front of the webcam")
    drive_parser.add_argument("--camera", type=int, default=0, help="webcam number for --by hand")
    drive_parser.add_argument("--no-preview", action="store_true",
                              help="do not open the camera window")
    drive_parser.add_argument("--config", required=True)
    drive_parser.add_argument("--combo", action="store_true",
                              help="--by hand: blinks and clenches also run the [combo] commands")
    drive_parser.add_argument("--no-eeg", action="store_true",
                              help="--by hand without the headband: the camera alone starts and "
                              "steers")
    drive_parser.add_argument("--threshold", type=threshold_value,
                              help="alpha threshold from `calibrate`")
    drive_parser.add_argument("--arm", action="store_true",
                              help="move the real arm through Minh's API")
    drive_parser.add_argument("--api-url", help="arm API base URL; default from [arm_api]")
    drive_parser.add_argument("--seconds", type=float, default=300.0)
    drive_parser.add_argument("--lsl-source")
    drive_parser.add_argument("--log")
    drive_parser.add_argument("--no-log", action="store_true")

    calibrate_parser = commands.add_parser(
        "calibrate", help="eyes open/closed and jaw clenches: suggest a threshold")
    calibrate_parser.add_argument("--config", required=True)
    calibrate_parser.add_argument("--seconds", type=phase_seconds, default=30,
                                  help="length of each eyes phase, at least 10")
    calibrate_parser.add_argument("--output", default="data/calibration")
    calibrate_parser.add_argument("--lsl-source")

    record_parser = commands.add_parser(
        "record", help="guided raw EEG recording: blinks, eyes closed, clenches (no arm)")
    record_parser.add_argument("--config", required=True)
    record_parser.add_argument("--output", default="data/raw")
    record_parser.add_argument("--lsl-source")

    face_parser = commands.add_parser(
        "face", help="show eyes open/closed and jaw clenches live (no arm)")
    face_parser.add_argument("--config", required=True)
    face_parser.add_argument("--threshold", type=threshold_value,
                             help="alpha threshold; default: the newest calibration file")
    face_parser.add_argument("--calibration", default="data/calibration",
                             help="folder of calibration files")
    face_parser.add_argument("--confirm", type=int, choices=range(1, 6), default=2,
                             metavar="N", help="seconds in a row before the eyes state "
                             "changes (1-5, default 2)")
    face_parser.add_argument("--seconds", type=float, default=600.0)
    face_parser.add_argument("--verbose", action="store_true",
                             help="also print the alpha score of every second")
    face_parser.add_argument("--log", help="write events to this JSON-lines file")
    face_parser.add_argument("--lsl-source")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run(args)
        if args.command == "drive":
            return run_head_drive(args)
        if args.command == "calibrate":
            return run_calibration(args)
        if args.command == "face":
            return run_face(args)
        if args.command == "record":
            return run_record(args)
        return replay(args.config, args.input, args.arm_demo)
    except (OSError, KeyError, ValueError, RuntimeError, ReplayError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
