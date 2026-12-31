"""Pilot recordings made with the project's own headband (data/), scored offline.

Three questions, one step each (run with the Python of UBM/.venv, after the public benchmark):

    python benchmark/volunteer_pilot.py transfer   # Key 1 decoders trained on public dataset A only,
                                                   # applied to every pilot session: no data from the wearer
    python benchmark/volunteer_pilot.py within     # the project's own comparison (telekinetic.ablation):
                                                   # every decoder trained on the wearer, 5 folds of whole cues
    python benchmark/volunteer_pilot.py keys       # both keys as the live system runs them: raw alpha with
                                                   # the threshold of block 1, then the live clench detector
    python benchmark/volunteer_pilot.py report     # paper/generated/table_pilot*.tex, numbers_pilot.tex

Each step stores its part of benchmark/results/pilot.json. Nothing here can reach the arm: it reads
recordings and writes files. The clench detector is never fed by a decoder.
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "UBM"), str(ROOT / "muse-mycobot-bci" / "src")]
import twokey_benchmark as B  # noqa: E402

FS, HOP = B.FS, B.HOP
SAME_PERSON = dict(P00="P01")  # session code -> the person's code, where they differ
PILOT, FILE = ROOT / "data", B.RESULTS / "pilot.json"
OUT = ROOT / "paper" / "generated"
CLOSED = ("closed", "closed_only", "cmd_close")          # still, eyes closed
STILL = ("rest", "pause")                                # still, eyes open
BUSY = ("talk", "chew", "yawn", "free", "head")          # eyes open, doing something (cues of 15 s or more)
SYSTEMS = ("alpha", "bands_lr", "eegnet", "ubm_lr")
# The offline comparison knows the cue names of the `ablation` recorder; the volunteer session has more.
ABLATION = dict(closed="closed", closed_only="closed", cmd_close="closed", rest="rest", pause="rest",
                clench="jaw", jaw="jaw", turn="head", head="head", talk="talk", chew="chew", yawn="yawn",
                free="free", blink="blink")
# the rows of the comparison the paper quotes: alpha power + LDA (the trained form of raw alpha), EEGNet, UBM
ALPHA_OWN = "PSD 8-12 Hz + LDA + cổng"
PAIR = ("EEGNet + cổng (pipeline)", "UBM + logistic + cổng")
TRIO = (ALPHA_OWN, *PAIR)


def load():
    """Every pilot session as a recording of the benchmark, plus its cues, clock and motion data."""
    recs = []
    for path in sorted(PILOT.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            eeg, t, imu, imu_t = np.nan_to_num(f["eeg"]), f["eeg_t"], f["imu"], f["imu_t"]
            cues, meta = json.loads(str(f["cues"])), json.loads(str(f["meta"]))
        at = lambda s: int(np.searchsorted(t, s))  # noqa: E731
        raw = [(label, at(a), at(b), block) for label, a, b, block in cues]
        eyes = [("closed" if k in CLOSED else "open", lo, hi) for k, lo, hi, _ in raw if k in CLOSED + STILL + BUSY]
        # P00 is the person of P01 in an earlier session with the `ablation` recorder: five sessions, four people
        subject = "P00" if meta["subject"] == "viet" else meta["subject"]
        recs.append(dict(id=f"V_{subject}", dataset="V", subject=subject, session=path.stem, task="pilot",
                         protocol=meta.get("protocol", "ablation"), path=path, eeg=eeg, t=t, imu=imu, imu_t=imu_t,
                         mains=50.0, gaps=np.flatnonzero(np.diff(t) > 0.25) + 1, raw=raw, segments=eyes,
                         cues=np.empty(0, int)))
    return recs


def kinds(rec, length=B.MAIN):
    """The cue each window lies wholly inside (2 s after its start, as the benchmark trims), and its block."""
    named = B.window_table({**rec, "segments": [c[:3] for c in rec["raw"]]}, length)[2]
    block = np.full(len(named), -1)
    ends = rec["ends"]
    for _, lo, hi, number in rec["raw"]:
        block[(ends - int(length * FS) >= lo) & (ends <= hi)] = number
    return named, block


def store(part, value):
    data = json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}
    data[part] = value
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{part}: stored in {FILE}")


# ---- both keys ------------------------------------------------------------------------------

def veto_trace(rec, config):
    """Per EEG sample: whether the motion veto of the pipeline (UBM/config.toml) is active."""
    from telekinetic.gates import MotionGate
    gate, out, used, t = MotionGate(config), np.zeros(len(rec["eeg"]), bool), 0, rec["t"]
    for lo in range(0, len(t), 32):
        now = t[min(lo + 31, len(t) - 1)]
        upto = int(np.searchsorted(rec["imu_t"], now, side="right"))
        gate.push(rec["imu"][used:upto], rec["imu_t"][used:upto])
        used, out[lo:lo + 32] = upto, gate.veto(now) is not None
    return out


def two_keys(rec, scores, threshold, onsets, veto):
    """Cued commands carried out and unintended ones, for one Key 1 score and the live clench detector.

    A command = a clench onset within CONFIRM_S after a positive Key 1 window (activations() of the
    benchmark). Cued: within CUE_S of a "clench now" cue that follows "close your eyes"."""
    positive = (scores >= threshold) & rec["valid"]
    armed = rec["ends"][positive]
    confirmed = lambda c: bool(((armed <= c) & (armed > c - B.CONFIRM_S * FS)).any())  # noqa: E731
    cued = np.zeros(len(rec["eeg"]), bool)
    commands, with_veto, delays, fired = [], [], [], []
    for label, lo, hi, _ in rec["raw"]:
        if label in ("clench", "cmd_clench"):
            cued[lo:lo + int(B.CUE_S * FS)] = True
        if label == "cmd_clench":
            mine = onsets[(onsets >= lo) & (onsets <= lo + B.CUE_S * FS)]
            commands.append(any(confirmed(c) for c in mine))
            with_veto.append(any(confirmed(c) and not veto[c] for c in mine))
        if label == "cmd_close":
            first = rec["ends"][positive & (rec["ends"] > lo) & (rec["ends"] <= hi + HOP)]
            fired.append(bool(len(first)))
            delays += [(first[0] - lo) / FS] if len(first) else []
    stray = [c for c in onsets[~cued[onsets]] if confirmed(c)]
    return dict(trials=len(commands), commands=int(sum(commands)), commands_veto=int(sum(with_veto)),
                key1_fired=int(sum(fired)), delay_s=float(np.median(delays)) if delays else None,
                unintended=len(stray), unintended_veto=int(sum(not veto[c] for c in stray)))


def clench_parts(rec, clench, motion):
    onsets = B.clench_onsets(rec, clench)
    starts = np.array([lo for label, lo, _, _ in rec["raw"] if label == "clench"], int)
    hit = B.cue_hits(onsets, starts)[0]
    return onsets, veto_trace(rec, motion), dict(clench_cues=len(hit), clench_found=int(hit.sum()))


def keys():
    """Raw alpha with the threshold of the wearer's own block 1, then the live clench detector."""
    clench = tomllib.loads((ROOT / "muse-mycobot-bci" / "configs" / "dry_run.toml").read_text())["clench"]
    motion = tomllib.loads((ROOT / "UBM" / "config.toml").read_text(encoding="utf-8"))["motion"]
    out = {}
    for rec in load():
        if rec["protocol"] == "ablation":  # no command trials in that recorder
            continue
        rec["ends"], rec["valid"], _ = B.window_table(rec, B.MAIN)
        scores = B.raw_features(rec, B.MAIN)["alpha"]
        named, block = kinds(rec)
        calibration = scores[(named == "rest") & (block == 1) & rec["valid"]]
        onsets, veto, row = clench_parts(rec, clench, motion)
        free = np.zeros(len(rec["eeg"]), bool)
        for label, lo, hi, _ in rec["raw"]:
            free[lo:hi] |= label == "free"
        out[rec["subject"]] = dict(row, **two_keys(rec, scores, float(np.percentile(calibration, B.OPEN_PERCENTILE)),
                                                   onsets, veto),
                                   minutes=len(rec["eeg"]) / FS / 60, veto_free=float(veto[free].mean()))
        print(rec["subject"], out[rec["subject"]], flush=True)
    store("keys", out)


# ---- no data from the wearer ----------------------------------------------------------------

def transfer(threads=4):
    """Train on public dataset A (all 13 people), test on every pilot session. Thresholds come from
    dataset A too, as in the benchmark's A_to_B design, so nothing of the wearer is used."""
    clench = tomllib.loads((ROOT / "muse-mycobot-bci" / "configs" / "dry_run.toml").read_text())["clench"]
    motion = tomllib.loads((ROOT / "UBM" / "config.toml").read_text(encoding="utf-8"))["motion"]
    a, pilot, rest = B.prepare(B.load_a(), B.MAIN), B.prepare(load(), B.MAIN), ("closed", "open")
    fitted, file, cache, out = B.fit_key1(a, rest, B.by_subject), B._eegnet_file("A_to_pilot"), {}, {}
    if file.exists():
        with np.load(file) as f:
            if any(f"test_{r['id']}" not in f or len(f[f"test_{r['id']}"]) != len(B.eegnet_windows(r)["ends1"])
                   for r in pilot):
                file.unlink()  # a session was added or changed: train again
    if not file.exists():
        np.savez_compressed(file, **B.eegnet_train("A_to_pilot", a, rest, B.by_subject, pilot, threads))
    for rec in pilot:
        entry = B.apply_key1(fitted, rec)
        entry["eegnet"] = B.eegnet_key1("A_to_pilot", a, rest, B.by_subject, rec, cache)[:2]
        named, _ = kinds(rec)
        closed, still, busy = (rec["valid"] & np.isin(named, group) for group in (CLOSED, STILL, BUSY))
        onsets = veto = None
        if rec["protocol"] != "ablation":
            onsets, veto, _ = clench_parts(rec, clench, motion)
        row = dict(windows=dict(closed=int(closed.sum()), still=int(still.sum()), busy=int(busy.sum())))
        for system in SYSTEMS:
            scores, threshold = entry[system]
            both = closed | still | busy
            row[system] = dict(
                auroc_still=B.auc(scores[closed | still], closed[closed | still].astype(int)),
                auroc_all=B.auc(scores[both], closed[both].astype(int)),
                sensitivity=float((scores[closed] >= threshold).mean()),
                false_positive_rate=float((scores[still | busy] >= threshold).mean()),
                **(two_keys(rec, scores, threshold, onsets, veto) if onsets is not None else {}))
        out[rec["subject"]] = row
        print(rec["subject"], {s: round(row[s]["auroc_all"], 3) for s in SYSTEMS}, flush=True)
    store("transfer", out)


# ---- trained on the wearer ------------------------------------------------------------------

def within(threads=4):
    """telekinetic.ablation on each session, unchanged except that the volunteer cue names are mapped
    onto the ones it knows and that free use and cued blinks count as idle activities. A session of
    the `ablation` recorder goes in as it is. Sessions already scored are kept."""
    from telekinetic import ablation, load_config
    from telekinetic.protocol import load_recording, save_recording
    ablation.IDLE = (*ablation.IDLE, "free", "blink")  # in this process only
    config = load_config(None)
    config = {**config, "ubm": {**config["ubm"], "task": "alpha", "threads": threads}}
    out = json.loads(FILE.read_text(encoding="utf-8")).get("within", {}) if FILE.exists() else {}
    for rec in load():
        if out.get(rec["subject"], {}).get("session") == rec["session"]:
            continue
        data = load_recording(rec["path"])
        meta = data.pop("meta")
        if rec["protocol"] != "ablation":
            data["cues"] = [(ABLATION[label], a, b, r) for label, a, b, r in data["cues"] if label in ABLATION]
        mapped = save_recording(B.DATA / "pilot_mapped" / f"{rec['subject']}.npz", **data,
                                **{**meta, "subject": rec["subject"]})
        result = ablation.run_participant(rec["subject"], [mapped], config)
        out[rec["subject"]] = dict(session=rec["session"], systems=result["systems"], windows=result["windows"], folds=result["folds"],
                                   warnings=result["warnings"])
        print(rec["subject"], {k: (round(result["systems"][k]["balanced_accuracy"], 2),
                                   round(result["systems"][k]["false_per_min"], 2)) for k in PAIR}, flush=True)
    store("within", out)


# ---- tables for the paper -------------------------------------------------------------------

def report():
    data = json.loads(FILE.read_text(encoding="utf-8"))
    keys_, move, own = data["keys"], data["transfer"], data["within"]
    people = sorted(move)
    f2 = lambda v: "--" if v is None else f"{v:.2f}"  # noqa: E731
    lines = ["\\begin{tabular}{lcccccccccc}", "\\toprule",
             " & \\multicolumn{4}{c}{AUROC, no data from the wearer} & \\multicolumn{3}{c}{Bal.\\ acc., trained on wearer}"
             " & \\multicolumn{3}{c}{False questions/idle min} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
             "Session & Raw alpha & Bands+LR & EEGNet & UBM+LR & Alpha+LDA & EEGNet & UBM+LR & Alpha+LDA & EEGNet & UBM+LR \\\\",
             "\\midrule"]
    for p in people:
        lines.append(" & ".join([p, *(f2(move[p][s]["auroc_all"]) for s in SYSTEMS),
                                 *(f2(own[p]["systems"][k][m]) for m in ("balanced_accuracy", "false_per_min")
                                   for k in TRIO)]) + " \\\\")
    mean = lambda values: float(np.mean(values))  # noqa: E731
    lines += ["\\midrule", " & ".join(
        ["Mean", *(f2(mean([move[p][s]["auroc_all"] for p in people])) for s in SYSTEMS),
         *(f2(mean([own[p]["systems"][k][m] for p in people])) for m in ("balanced_accuracy", "false_per_min")
           for k in TRIO)]) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    (OUT / "table_pilot.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with_trials = sorted(keys_)
    names = dict(alpha="Raw alpha", bands_lr="Bands+LR", eegnet="EEGNet", ubm_lr="UBM+LR")
    rows = ["\\begin{tabular}{lccc}", "\\toprule", "Key 1, then clench & Commands & Unintended & with veto \\\\", "\\midrule"]
    total = sum(keys_[p]["trials"] for p in with_trials)
    add = lambda name, block: rows.append(  # noqa: E731
        f"{name} & {sum(block[p]['commands'] for p in with_trials)}/{total} & "
        f"{sum(block[p]['unintended'] for p in with_trials)} & {sum(block[p]['unintended_veto'] for p in with_trials)} \\\\")
    add("Raw alpha, own block 1", keys_)
    rows.append("\\midrule")
    for s in SYSTEMS:
        add(names[s] + ", public data only", {p: move[p][s] for p in with_trials})
    rows += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "table_pilot_keys.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    tag = dict(alpha="Alpha", bands_lr="Bands", eegnet="Eegnet", ubm_lr="Ubm")
    n = {"PilotSessions": len(people), "PilotKeySessions": len(with_trials), "PilotTrials": total,
         "PilotClenchFound": sum(keys_[p]["clench_found"] for p in with_trials),
         "PilotClenchCues": sum(keys_[p]["clench_cues"] for p in with_trials),
         "PilotMinutes": f"{sum(keys_[p]['minutes'] for p in with_trials):.0f}"}
    for s in SYSTEMS:
        n[f"PilotAuc{tag[s]}"] = f2(mean([move[p][s]["auroc_all"] for p in people]))
        n[f"PilotAucStill{tag[s]}"] = f2(mean([move[p][s]["auroc_still"] for p in people]))
        n[f"PilotCmd{tag[s]}"] = sum(move[p][s]["commands"] for p in with_trials)
        n[f"PilotUn{tag[s]}"] = sum(move[p][s]["unintended"] for p in with_trials)
        n[f"PilotUnVeto{tag[s]}"] = sum(move[p][s]["unintended_veto"] for p in with_trials)
        n[f"PilotBest{tag[s]}"] = sum(max(SYSTEMS, key=lambda k: move[p][k]["auroc_all"]) == s for p in people)
        n[f"PilotSens{tag[s]}"] = f"{100 * mean([move[p][s]['sensitivity'] for p in people]):.0f}"
        n[f"PilotFpr{tag[s]}"] = f"{100 * mean([move[p][s]['false_positive_rate'] for p in people]):.0f}"
    with np.load(next((B.DATA / "twokey_embeddings" / f"tiny_{B.MAIN:g}s").glob("V_*.npz"))) as f:
        n["UbmWidth"] = f["x"].shape[1]
    n["PilotCmdOwnAlpha"] = sum(keys_[p]["commands"] for p in with_trials)
    n["PilotUnintended"] = sum(keys_[p]["unintended"] for p in with_trials)
    n["PilotUnintendedVeto"] = sum(keys_[p]["unintended_veto"] for p in with_trials)
    n["PilotUbmAboveEegnet"] = sum(move[p]["ubm_lr"]["auroc_all"] > move[p]["eegnet"]["auroc_all"] for p in people)
    n["PilotUbmAboveAlpha"] = sum(move[p]["ubm_lr"]["auroc_all"] > move[p]["alpha"]["auroc_all"] for p in people)
    for k, name in zip(TRIO, ("Alpha", "Eegnet", "Ubm")):
        n[f"PilotOwnAcc{name}"] = f2(mean([own[p]["systems"][k]["balanced_accuracy"] for p in people]))
        n[f"PilotOwnFalse{name}"] = f2(mean([own[p]["systems"][k]["false_per_min"] for p in people]))
    persons = sorted({SAME_PERSON.get(p, p) for p in people})
    each = lambda get: mean([mean([get(p) for p in people if SAME_PERSON.get(p, p) == who]) for who in persons])  # noqa: E731
    n["PilotPeople"] = len(persons)
    for s in SYSTEMS:  # a person's sessions are averaged first, so nobody counts twice
        n[f"PilotPersonAuc{tag[s]}"] = f2(each(lambda p: move[p][s]["auroc_all"]))
    for k, name in zip(TRIO, ("Alpha", "Eegnet", "Ubm")):
        n[f"PilotPersonAcc{name}"] = f2(each(lambda p: own[p]["systems"][k]["balanced_accuracy"]))
        n[f"PilotPersonFalse{name}"] = f2(each(lambda p: own[p]["systems"][k]["false_per_min"]))
    e, u = PAIR
    best = lambda p, m, pick: pick(TRIO, key=lambda k: own[p]["systems"][k][m])  # noqa: E731
    # Segments the gates rejected count as wrong; the gates are the same for every decoder.
    scored = [own[p]["systems"][ALPHA_OWN] for p in people]
    n["PilotSegments"] = sum(s["segments"] for s in scored)
    n["PilotSegmentsRejected"] = sum(round(s["segments"] * (1 - s["coverage"])) for s in scored)
    n["PilotOwnAlphaBestAcc"] = sum(best(p, "balanced_accuracy", max) == ALPHA_OWN for p in people)
    n["PilotOwnAlphaVsEegnetAcc"] = sum(own[p]["systems"][ALPHA_OWN]["balanced_accuracy"]
                                        >= own[p]["systems"][e]["balanced_accuracy"] for p in people)
    n["PilotOwnAlphaFewerFalse"] = sum(own[p]["systems"][ALPHA_OWN]["false_per_min"]
                                       <= own[p]["systems"][e]["false_per_min"] for p in people)
    n["PilotOwnEegnetAhead"] = sum(own[p]["systems"][e]["balanced_accuracy"] > own[p]["systems"][u]["balanced_accuracy"]
                                   for p in people)
    n["PilotOwnUbmMoreFalse"] = sum(own[p]["systems"][u]["false_per_min"] > own[p]["systems"][e]["false_per_min"]
                                    for p in people)
    (OUT / "numbers_pilot.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in n.items()),
                                           encoding="utf-8")
    print("\n".join(lines), "\n", "\n".join(rows), "\n", n)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("keys", "transfer", "within", "report"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.step in ("transfer", "within"):
        globals()[args.step](args.threads)
    else:
        globals()[args.step]()


if __name__ == "__main__":
    main()
