"""Write docs/data.js from the benchmark results, so no number on the site is typed by hand.

Run again after benchmark/results/results.json or paper/generated change:  python docs/build_data.py
"""
import json
import re
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent.parent
results = json.loads((ROOT / "benchmark/results/results.json").read_text(encoding="utf-8"))
DECODERS = ["alpha", "bands_lr", "eegnet", "ubm_lr"]
DESIGNS = ["A_session", "A_subject", "B_calibrated", "A_to_B"]


def auroc(seconds, design, decoder):
    people = results["key1"][seconds][design][decoder].values()
    return round(fmean(p["auroc"] for p in people), 3)


# The 95 % intervals are bootstrapped by benchmark/make_report.py; read them from its table.
table = (ROOT / "paper/generated/table_key1.tex").read_text(encoding="utf-8")
spans = [[float(a), float(b)] for a, b in re.findall(r"& \d\.\d\d \[(\d\.\d\d), (\d\.\d\d)\]", table)]
assert len(spans) == len(DESIGNS) * len(DECODERS)

macros = {}
for name in ("numbers.tex", "numbers_pilot.tex"):
    text = (ROOT / "paper/generated" / name).read_text(encoding="utf-8")
    macros.update(re.findall(r"\\newcommand\{\\(\w+)\}\{([^{}]*)\}", text))


def curve(design, decoder):
    """[percentile of the threshold, unintended commands per eyes-open minute, share carried out]"""
    def mean(people, key):
        return round(fmean(p[key] for p in people.values() if p[key] is not None), 3)
    return [[float(level), mean(people, "false_per_min_open"), mean(people, "success")]
            for level, people in results["sweep"]["2"][design][decoder].items()]


def count(name):
    return int(macros[name])


data = {
    "auroc": {s: {d: {k: auroc(s, d, k) for k in DECODERS} for d in DESIGNS} for s in ("1", "2", "4")},
    "ci": {d: {k: spans[4 * i + j] for j, k in enumerate(DECODERS)} for i, d in enumerate(DESIGNS)},
    "people": {d: len(results["key1"]["2"][d]["alpha"]) for d in DESIGNS},
    "sweep": {d: {k: curve(d, k) for k in DECODERS} for d in ("B_calibrated", "A_to_B")},
    "clench": [[round(p["floor_uv2"], 1), p["sensitivity"]] for p in results["key2"].values()
               if p.get("sensitivity") is not None],
    "twokey": {
        "minutes": count("OpenMinutesBCal"), "cues": count("CuesBCal"),
        "unintended": {"clench": count("OpenCountBCalKTwo"), "alpha": count("OpenCountBCalAlpha"),
                       "eegnet": count("OpenCountBCalEegnet"), "ubm_lr": count("OpenCountBCalUbm")},
        "done": {"clench": count("HitsBCalKTwo"), "alpha": count("HitsBCalAlpha"),
                 "eegnet": count("HitsBCalEegnet"), "ubm_lr": count("HitsBCalUbm")}},
    "pilot": {
        "minutes": count("PilotMinutes"), "trials": count("PilotTrials"),
        "free": {"own": count("PilotUnintended"), "eegnet": count("PilotUnEegnet"), "ubm_lr": count("PilotUnUbm")},
        "veto": {"own": count("PilotUnintendedVeto"), "eegnet": count("PilotUnVetoEegnet"),
                 "ubm_lr": count("PilotUnVetoUbm")}},
}
target = ROOT / "docs/data.js"
target.write_text("// Written by docs/build_data.py from the benchmark results. Do not edit by hand.\n"
                  "window.DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
print(f"wrote {target}")
