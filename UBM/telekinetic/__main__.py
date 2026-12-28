"""Command line: python -m telekinetic {live,calibrate,session,train,compare,benchmark,ablation,volunteer,ubm,fif,stream}"""
import argparse
import os
import re
import sys
from datetime import datetime

from . import ROOT, load_config
from .fusion import MODES

MODELS, RECORDINGS = ROOT / "models", ROOT / "recordings"


def subject_name(text):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", text):
        raise argparse.ArgumentTypeError("chỉ dùng chữ không dấu, số, _ và -")
    return text


def parse(argv):
    parser = argparse.ArgumentParser(prog="telekinetic")
    parser.add_argument("--config", help="tệp cấu hình khác config.toml")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, text, subject=True, headband=False, arm=False):
        p = commands.add_parser(name, help=text)
        if subject:
            p.add_argument("--subject", type=subject_name, default="me", help="mã người đo (mặc định: me)")
        if headband:
            p.add_argument("--name", help="tên Bluetooth của vòng, ví dụ Muse-1234")
            p.add_argument("--simulate", action="store_true", help="tín hiệu mô phỏng, không cần vòng")
        if arm:
            p.add_argument("--speed", type=float, default=1.0, help="tốc độ phát khi mô phỏng/phát lại")
            p.add_argument("--no-lsl", action="store_true", help="không phát kết quả ra LSL")
            p.add_argument("--no-sound", action="store_true")
            p.add_argument("--arm", metavar="IP", help="địa chỉ Raspberry Pi của tay máy (chạy pi/arm_server.py)")
            p.add_argument("--arm-token", default=os.environ.get("TELEKINETIC_ARM_TOKEN"),
                           help="mã bí mật, giống trên Pi")
        return p

    p = add("live", "đoán ý nghĩ, hỏi xác nhận, ra lệnh", headband=True, arm=True)
    p.add_argument("--decoder", choices=("eegnet", "shallow", "psd_lda", "muse"), default="eegnet")
    p.add_argument("--condition", choices=tuple(MODES), default="C",
                   help="A: không xác nhận, B: nghĩ lại lần nữa, C: cắn hàm")
    p.add_argument("--replay", help="phát lại một tệp .npz thay cho vòng Muse")
    p.add_argument("--duration", type=float, help="tự dừng sau số giây này")

    add("calibrate", "hiệu chuẩn khoảng 5,5 phút rồi huấn luyện", headband=True)
    p = add("session", "phiên nghiên cứu 6 phút, có hỏi xác nhận trực tiếp", headband=True, arm=True)
    p.add_argument("--condition", choices=tuple(MODES), required=True)
    p.add_argument("--seed", type=int, help="thứ tự ngẫu nhiên của các lượt")
    p = add("train", "huấn luyện lại từ bản hiệu chuẩn mới nhất")
    p.add_argument("--input")
    add("compare", "so sánh pipeline với baseline trên dữ liệu của bạn")
    p = add("benchmark", "so sánh trên bộ dữ liệu Muse 2 công khai", subject=False)
    p.add_argument("--workers", type=int, default=3)
    p = add("ablation", "ghi khoảng 10 phút cho so sánh ngoại tuyến: nhiệm vụ, nghỉ, nói, nhai, ngáp", headband=True)
    p.add_argument("--task", choices=("alpha", "imagery"), help="ghi đè [ubm] task")
    p = add("volunteer", "ghi phiên tình nguyện viên khoảng 12 phút (VOLUNTEER_RECORDING_GUIDE.md)", headband=True)
    p.add_argument("--full", action="store_true", help="phiên đầy đủ 27 phút, 13 phần")
    p.add_argument("--seed", type=int, help="thứ tự các phần 6-12 và độ dài các lượt ra lệnh (mặc định: ngẫu nhiên)")
    p = add("ubm", "so sánh Universal Brain với các mô hình khác, chỉ ngoại tuyến")
    p.add_argument("--input", nargs="+", metavar="NPZ", help="mỗi tệp .npz là một người, thay cho --subject")
    p.add_argument("--public", action="store_true", help="dùng 3 bản ghi công khai nhỏ (tải khoảng 15 MB)")
    p.add_argument("--task", choices=("alpha", "imagery"), help="ghi đè [ubm] task")
    p.add_argument("--context", choices=("grow", "strict"), help="ghi đè [ubm] context")
    p.add_argument("--size", choices=("xtiny", "tiny", "small", "base"), help="ghi đè [ubm] size")
    p.add_argument("--workers", type=int, default=1)
    p = add("fif", "chuyển bản ghi .npz sang .fif của MNE (đầu vào của Universal Brain)")
    p.add_argument("--input", nargs="+", metavar="NPZ", help="các tệp .npz; mặc định: mọi bản ghi của --subject")
    p = add("stream", "chỉ phát Muse 2 ra LSL", subject=False)
    p.add_argument("--name")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def latest(subject, kind):
    files = sorted(f for f in (RECORDINGS / subject).glob(f"{kind}_*.npz") if "partial" not in f.stem)
    if not files:
        raise RuntimeError(f"Chưa có bản ghi {kind} của '{subject}'. Chạy calibrate trước.")
    return files[-1]


def new_path(subject, kind):
    return RECORDINGS / subject / f"{kind}_{datetime.now():%Y%m%d_%H%M%S}.npz"


def connect(name, config):
    from .live import wait_for_contact
    from .sources import LslSource
    source = LslSource(name)
    try:
        wait_for_contact(source, config)
    except BaseException:
        source.close()
        raise
    return source


def calibrate(args, config):
    from .live import record
    from .protocol import calibration_cues, save_recording
    cues, path = calibration_cues(list(config["tasks"])), new_path(args.subject, "calibration")
    if args.simulate:
        from .simulate import make_recording
        rec = make_recording(cues)
        meta = rec.pop("meta")
        save_recording(path, **rec, **meta)
    else:
        source = connect(args.name, config)
        try:
            record(source, cues, path, subject=args.subject)
        finally:
            source.close()
    train(args.subject, path, config)


def record_ablation(args, config):
    """Only records: this protocol is never used to train the live model."""
    from .fif import convert_after_recording
    from .protocol import ablation_cues, alpha_cues, save_recording, volunteer_cues
    extra = {}
    if args.command == "volunteer":
        seed = int(datetime.now().timestamp()) if args.seed is None else args.seed
        cues, path = volunteer_cues(seed, full=args.full), new_path(args.subject, "volunteer")
        extra = dict(protocol_seed=seed, protocol="full" if args.full else "short")
        print("LƯU Ý: ở các lượt NHẮM MẮT hãy nhắm mắt, dù dòng dưới ghi 'Luôn mở mắt'. "
              "Mỗi tiếng bíp là một việc. Khi đang nhắm mắt, tiếng bíp kế tiếp nghĩa là mở mắt; "
              "riêng lượt RA LỆNH thì cắn hàm 1 lần rồi mở mắt.")
    elif (args.task or config["ubm"]["task"]) == "alpha":
        cues, path = alpha_cues(), new_path(args.subject, "alpha")
        # record() in live.py tells everyone to keep the eyes open; that file must stay unchanged.
        print("LƯU Ý: ở lượt NHẮM MẮT hãy nhắm mắt, dù dòng dưới ghi 'Luôn mở mắt'. Nghe bíp thì mở mắt ra đọc.")
    else:
        cues, path = ablation_cues(list(config["tasks"])), new_path(args.subject, "ablation")
    if args.simulate:
        from .simulate import make_recording
        rec = make_recording(cues)
        meta = rec.pop("meta")
        save_recording(path, **rec, **meta, **extra)
    else:
        from .live import record
        source = connect(args.name, config)
        try:
            record(source, cues, path, subject=args.subject, **extra)
        finally:
            source.close()
    print("Đã lưu", path)
    convert_after_recording(path)


def ubm(args, config):
    from pathlib import Path
    from .ablation import run
    settings = {**config["ubm"], **{k: getattr(args, k) for k in ("task", "context", "size") if getattr(args, k)}}
    if args.public and settings["task"] == "alpha":
        if args.task:
            raise ValueError("Bộ dữ liệu công khai không có lượt nhắm mắt; dùng --task imagery.")
        settings["task"] = "imagery"
        print("Bộ dữ liệu công khai không có lượt nhắm mắt: so sánh tưởng tượng vận động.")
    alpha = settings["task"] == "alpha"
    if args.input or args.public:
        from .public_data import sample
        people = {Path(p).stem: [p] for p in args.input or sample()}
        name = "files" if args.input else "public"
    else:
        folder = RECORDINGS / args.subject
        kinds = ("alpha",) if alpha else ("calibration", "ablation", "session?")
        files = [p for kind in kinds for p in sorted(folder.glob(f"{kind}_*.npz"))
                 if "partial" not in p.stem]
        if not files:
            raise RuntimeError(f"Chưa có bản ghi nào của '{args.subject}' cho nhiệm vụ này. "
                               f"Chạy: run.cmd ablation --subject {args.subject} --task {settings['task']}")
        people, name = {args.subject: files}, args.subject
    name += "_alpha" if alpha else ""
    print(run(people, {**config, "ubm": settings}, f"{name}_{settings['size']}_{settings['context']}", args.workers))


def train(subject, path, config):
    from .protocol import load_recording
    from .training import train_user
    print("Đang huấn luyện từ", path)
    info, warnings = train_user(load_recording(path), config, MODELS / subject)
    for text in warnings:
        print("CẢNH BÁO:", text)
    print("Xong. Cửa sổ sạch:", ", ".join(f"{k} {n}" for k, n in info["windows"].items()),
          "| thời gian huấn luyện (s):", info["train_seconds"])


def compare(args, config):
    from .decoders import labels_of, merge
    from .protocol import extract_windows, load_recording
    from .training import assign_folds, calibrate_gates, compare_session, cross_validate, write_report
    folder, labels = MODELS / args.subject, labels_of(config)
    calibration = load_recording(latest(args.subject, "calibration"))
    data = extract_windows(calibration, merge(config, calibrate_gates(calibration, config)[0]))
    folds = assign_folds(data)
    if folds is None:
        raise ValueError("Bản hiệu chuẩn không đủ dữ liệu sạch để kiểm định chéo.")
    sessions, synthetic = {}, bool(calibration["meta"].get("synthetic"))
    for path in sorted((RECORDINGS / args.subject).glob("session*_*.npz")):
        if "partial" not in path.stem:
            rec = load_recording(path)
            synthetic |= bool(rec["meta"].get("synthetic"))
            sessions[path.stem] = compare_session(rec, config, folder)
    print(write_report(folder, labels, cross_validate(data, len(labels), folds), sessions, synthetic))
    print("Đã lưu", folder / "report.md")


def open_arm(args, config):
    from .arm import PrintArm, RemoteArm
    if not args.arm:
        return PrintArm(config["tasks"])
    if not args.arm_token:
        raise RuntimeError("Cần --arm-token (hoặc biến môi trường TELEKINETIC_ARM_TOKEN).")
    host, _, port = args.arm.partition(":")
    return RemoteArm(config["tasks"], host, args.arm_token, int(port or 9100))


def live(args, config, session=False):
    from .decoders import load_model
    from .live import join, run_live
    from .pipeline import Pipeline
    from .protocol import load_recording, save_recording, session_cues
    from .sources import ReplaySource
    folder, decoder = MODELS / args.subject, None
    if (folder / "model.json").exists():
        name = "eegnet" if session else args.decoder
        decoder, config = load_model(folder, name, config)
        print(f"Dùng mô hình {name} của '{args.subject}'.")
    elif session:
        raise RuntimeError(f"'{args.subject}' chưa hiệu chuẩn. Chạy calibrate trước.")
    else:
        print("CHƯA HIỆU CHUẨN: chỉ xem được tín hiệu sạch, cắn hàm và cử động đầu. "
              "Ý nghĩ của mỗi người khác nhau nên phải chạy calibrate trước khi ra lệnh.")
    cues = session_cues(list(config["tasks"]), getattr(args, "seed", None) if session else 1)
    pipe = Pipeline(config, decoder, MODES[args.condition])
    arm, source = open_arm(args, config), None
    try:
        if not session and args.replay:
            source = ReplaySource(load_recording(args.replay), args.speed)
        elif args.simulate:
            from .simulate import make_recording
            session = True  # the simulated wearer needs cues to know what to think
            source = ReplaySource(make_recording(cues, seed=7, lead=3.0), args.speed)
        else:
            source = connect(args.name, config)
        result = run_live(source, pipe, arm, getattr(args, "duration", None), lsl=not args.no_lsl,
                          cues=cues if session else None, sound=not args.no_sound)
        if args.command == "session" and result["cues"]:
            kind = f"session{args.condition}" + ("" if result["finished"] else "_partial")
            print("Đã lưu", save_recording(new_path(args.subject, kind), *join(result["parts"]), result["cues"],
                                           condition=args.condition, subject=args.subject,
                                           synthetic=args.simulate, live_events=result["events"]))
    finally:
        arm.close()
        if source:
            source.close()


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse(argv)
    config = load_config(args.config)
    try:
        if args.command == "stream":
            from .muse_stream import main as stream_main
            stream_main(args.name, args.child)
        elif args.command == "calibrate":
            calibrate(args, config)
        elif args.command == "train":
            train(args.subject, args.input or latest(args.subject, "calibration"), config)
        elif args.command == "compare":
            compare(args, config)
        elif args.command in ("ablation", "volunteer"):
            record_ablation(args, config)
        elif args.command == "fif":
            from .fif import convert
            files = args.input or sorted((RECORDINGS / args.subject).glob("*.npz"))
            if not files:
                raise RuntimeError(f"Chưa có bản ghi nào của '{args.subject}'.")
            for file in files:
                print("Đã lưu", convert(file))
        elif args.command == "ubm":
            ubm(args, config)
        elif args.command == "benchmark":
            from .benchmark import run
            print(run(args.workers))
        else:
            live(args, config, session=args.command == "session")
    except (RuntimeError, ValueError, OSError) as error:
        print("\nLỖI:", error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nĐã dừng.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
