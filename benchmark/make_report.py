"""Turn benchmark/results/results.json into the tables, figures and numbers of the paper.

    python benchmark/make_report.py

Writes paper/generated/*.tex and *.pdf, and benchmark/results/summary.md. Every number in the
paper is a macro defined here, so the text cannot drift from the measured results.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "paper" / "generated"
MAIN = "2"
NAMES = dict(alpha="Raw alpha (live)", bands_lr="Raw band powers + LR", eegnet="EEGNet (pipeline)", ubm_lr="UBM + LR")
SHORT = dict(alpha="Alpha", bands_lr="Bands", eegnet="EEGNet", ubm_lr="UBM")
PROTOCOLS = dict(A_session="A: new session", A_subject="A: new person", B_calibrated="B: calibrated",
                 A_to_B="A$\\rightarrow$B: new dataset")
# Categorical slots 1-4 of the palette. Yellow sits near orange, so every series also has its own
# hatch or marker and is named on the axis or in the legend.
COLOURS = dict(alpha="#257de0", bands_lr="#f47230", ubm_lr="#00b894", eegnet="#f2a600")
HATCH = dict(alpha="", bands_lr="///", ubm_lr="...", eegnet="xxx")
OTHERS = ("alpha", "bands_lr", "eegnet")  # what Universal Brain is compared with
ACTIVITIES = {"EB:blink_open": "Blinks, eyes open", "MVO:rest_open": "Rest, eyes open",
              "MVO:move_open": "Head turns, eyes open", "EB:rest_closed": "Rest, eyes closed (EB)",
              "BT:rest_closed": "Rest, eyes closed (BT)", "MVC:rest_closed": "Rest, eyes closed (MVC)",
              "MVC:move_closed": "Head turns, eyes closed", "BT:clench_closed": "Between cued clenches"}


def values(rows, key, sub=None):
    out = {}
    for who, row in rows.items():
        v = row.get(key)
        if sub is not None and v is not None:
            v = v.get(sub)
        if v is not None:
            out[who] = float(v)
    return out


def mean_ci(v):
    """Mean over participants and a 95 % bootstrap interval (10 000 resamples of participants)."""
    x = np.array(list(v.values()) if isinstance(v, dict) else v, float)
    if not len(x):
        return None
    # a fresh generator per call: the same data gives the same interval in every table
    boot = np.random.default_rng(0).choice(x, (10_000, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(x)


def paired(a, b):
    """b minus a on the participants both have: mean difference, Wilcoxon p, wins and losses."""
    from scipy.stats import wilcoxon
    who = sorted(set(a) & set(b))
    d = np.array([b[w] - a[w] for w in who])
    if len(d) < 6 or not np.any(d):
        return dict(n=len(d), diff=float(d.mean()) if len(d) else None, p=None, wins=int((d > 0).sum()),
                    losses=int((d < 0).sum()))
    return dict(n=len(d), diff=float(d.mean()), p=float(wilcoxon(d).pvalue), wins=int((d > 0).sum()),
                losses=int((d < 0).sum()))


def holm(ps):
    """Holm-adjusted p-values for a family of tests (None stays None)."""
    index = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(index, key=lambda i: ps[i])
    out, running = list(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * ps[i]))
        out[i] = running
    return out


def fmt(stat, digits=2, ci=True):
    if stat is None:
        return "--"
    mean, lo, hi, _ = stat
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]" if ci else f"{mean:.{digits}f}"


def pfmt(p):
    return "--" if p is None else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def pmac(p):
    """A p-value for running text, with its relation: written as $p$\\Name."""
    return "" if p is None else ("${}<0.001$" if p < 0.001 else f"${{}}={p:.3f}$")


class Numbers:
    """Named numbers for the text: \\newcommand{\\name}{value}."""

    def __init__(self):
        self.items = {}

    def add(self, name, value, digits=2):
        assert name.isalpha(), name
        self.items[name] = value if isinstance(value, str) else (
            f"{value:d}" if isinstance(value, (int, np.integer)) else f"{value:.{digits}f}")

    def tex(self):
        return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in self.items.items())


def key1_table(result, length=MAIN):
    lines = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
             "Design & Key 1 decoder & AUROC & Bal.\\ acc. & Sens. & FPR & False/min \\\\", "\\midrule"]
    for protocol, title in PROTOCOLS.items():
        block = result["key1"][length][protocol]
        n = len(block["alpha"])
        for i, system in enumerate(NAMES):
            rows = block[system]
            cells = [fmt(mean_ci(values(rows, k)), ci=(k == "auroc")) for k in
                     ("auroc", "balanced_accuracy", "sensitivity", "false_positive_rate", "false_per_min")]
            lead = f"\\multirow{{{len(NAMES)}}}{{*}}{{\\shortstack[l]{{{title}\\\\($n={n}$)}}}}" if i == 0 else ""
            lines.append(f"{lead} & {NAMES[system]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule" if protocol != "A_to_B" else "\\bottomrule")
    return "\n".join(lines + ["\\end{tabular}"]) + "\n"


def key1_tests(result, length=MAIN):
    """UBM against each other decoder, per design, on AUROC. Holm over the twelve tests."""
    tests = []
    for protocol in PROTOCOLS:
        block = result["key1"][length][protocol]
        for other in OTHERS:
            tests.append(dict(protocol=protocol, other=other,
                              **paired(values(block[other], "auroc"), values(block["ubm_lr"], "auroc"))))
    for test, adjusted in zip(tests, holm([t["p"] for t in tests])):
        test["p_holm"] = adjusted
    lines = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
             "Design & UBM minus & $\\Delta$AUROC & better/worse & $p$ & $p_{\\mathrm{Holm}}$ \\\\", "\\midrule"]
    for t in tests:
        lines.append(f"{PROTOCOLS[t['protocol']]} & {SHORT[t['other']]} & {t['diff']:+.3f} & "
                     f"{t['wins']}/{t['losses']} & {pfmt(t['p'])} & {pfmt(t['p_holm'])} \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n", tests


def key2_table(result):
    rows = result["key2"]
    lines = ["\\begin{tabular}{@{}lc@{}}", "\\toprule", "Wearer's activity & Clench detections per min \\\\", "\\midrule"]
    for key, title in ACTIVITIES.items():
        lines.append(f"{title} & {fmt(mean_ci(values(rows, 'false_per_min_by', key)))} \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


MODES = (("key2_only", "Clench only (no Key 1)"), ("alpha_key1_only", "Raw alpha only (no Key 2)"),
         ("eegnet_key1_only", "EEGNet only (no Key 2)"), ("ubm_lr_key1_only", "UBM only (no Key 2)"),
         ("alpha", "Raw alpha $\\rightarrow$ clench (baseline)"), ("bands_lr", "Raw bands + LR $\\rightarrow$ clench"),
         ("eegnet", "EEGNet $\\rightarrow$ clench (pipeline)"), ("ubm_lr", "UBM $\\rightarrow$ clench (new)"))


def twokey_table(result, protocol, length=MAIN):
    block = result["twokey"][length][protocol]
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
             "System & Commands done & \\shortstack{False/min,\\\\eyes open} & \\shortstack{Head\\\\still} & \\shortstack{Head\\\\turns} \\\\", "\\midrule"]
    for mode, title in MODES:
        rows = block[mode]
        cells = [fmt(mean_ci(values(rows, k))) for k in ("success", "false_per_min_open", "false_per_min_open_still")]
        turns = list(values(rows, "false_per_min_by", "MVO:move_open").values())
        cells.append(f"{np.mean(turns):.2f}")  # mean only, to keep the table legible
        lines.append(f"{title} & " + " & ".join(cells) + " \\\\")
        if mode == "ubm_lr_key1_only":
            lines.append("\\midrule")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def length_table(result):
    """One row per decoder and one column group per design, so the table stays short."""
    lengths = ("1", "2", "4")
    groups = len(PROTOCOLS)
    lines = ["\\begin{tabular}{@{}l" + "ccc" * groups + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\shortstack{{{title.replace(': ', ':' + chr(92) * 2)}}}}}" for title in PROTOCOLS.values()) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 3 * g}-{4 + 3 * g}}}" for g in range(groups)),
             "Decoder & " + " & ".join(f"{k} s" for k in lengths * groups) + " \\\\", "\\midrule"]
    for system in NAMES:
        cells = [fmt(mean_ci(values(result["key1"][length][protocol][system], "auroc")), ci=False)
                 if length in result["key1"] else "--" for protocol in PROTOCOLS for length in lengths]
        lines.append(f"{SHORT[system]} & " + " & ".join(cells) + " \\\\")
    times = [f"{result['encoder_ms'][k]:.0f}" if k in result["encoder_ms"] else "--" for k in lengths]
    lines += ["\\midrule", f"\\multicolumn{{{1 + 3 * groups}}}{{@{{}}l@{{}}}}{{Encoder time per window: "
              + ", ".join(f"{ms}~ms ({k}~s)" for ms, k in zip(times, lengths)) + "} \\\\"]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                         "xtick.labelcolor": "#191919", "ytick.labelcolor": "#191919", "pdf.fonttype": 42,
                         "hatch.linewidth": 0.4, "legend.frameon": False})
    return plt


def figure_key1(result, length=MAIN):
    """AUROC of each participant (dots) and the mean (bar), per design and decoder."""
    plt = style()
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.9), sharey=True)
    for ax, (protocol, title) in zip(axes, PROTOCOLS.items()):
        block = result["key1"][length][protocol]
        for i, system in enumerate(NAMES):
            v = np.array(list(values(block[system], "auroc").values()))
            ax.bar(i, v.mean(), 0.62, color=COLOURS[system], hatch=HATCH[system], edgecolor="white", linewidth=0.8)
            jitter = np.random.default_rng(i).uniform(-0.2, 0.2, len(v))
            ax.scatter(i + jitter, v, s=5, color="#191919", linewidths=0, alpha=0.55, zorder=3)
            ax.text(i, 1.03, f"{v.mean():.2f}", ha="center", va="bottom", color="#191919", fontsize=7)
        ax.axhline(0.5, color="#666666", linewidth=0.5, linestyle=(0, (3, 3)))
        ax.set_xticks(range(len(NAMES)), [SHORT[s] for s in NAMES], fontsize=7)
        ax.set_title(title.replace("$\\rightarrow$", "→") + f" (n={len(block['alpha'])})", fontsize=7, pad=12)
        ax.set_ylim(0, 1.0)
        ax.tick_params(length=2)
    axes[0].set_ylabel("AUROC, eyes closed vs. open")
    axes[0].text(-0.42, 0.45, "chance", color="#666666", ha="left", va="top", fontsize=7,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig_key1.pdf")
    fig.savefig(OUT / "fig_key1.png", dpi=200)
    plt.close(fig)


def figure_twokey(result, protocol="B_calibrated", length=MAIN):
    """Unintended arm commands per minute by what the wearer was doing, for each system."""
    plt = style()
    block = result["twokey"][length][protocol]
    shown = (("key2_only", "Clench only", "#9c9c9c", ""), ("alpha", "Raw alpha → clench", COLOURS["alpha"], ""),
             ("eegnet", "EEGNet → clench", COLOURS["eegnet"], HATCH["eegnet"]),
             ("ubm_lr", "UBM → clench", COLOURS["ubm_lr"], HATCH["ubm_lr"]))
    acts = [k for k in ACTIVITIES if any(k in r["false_per_min_by"] for r in block["alpha"].values())]
    fig, ax = plt.subplots(figsize=(3.45, 3.3))
    height = 0.2
    for j, (mode, title, colour, hatch) in enumerate(shown):
        means = [mean_ci(values(block[mode], "false_per_min_by", a))[0] for a in acts]
        y = np.arange(len(acts)) + (j - 1.5) * height
        ax.barh(y, means, height * 0.9, color=colour, hatch=hatch, edgecolor="white", linewidth=0.6, label=title)
        for yy, m in zip(y, means):
            ax.text(m + 0.08, yy, f"{m:.2f}", va="center", ha="left", fontsize=7, color="#191919")
    ax.set_yticks(range(len(acts)), [ACTIVITIES[a] for a in acts])
    ax.invert_yaxis()
    ax.set_xlabel("Unintended commands per minute")
    ax.tick_params(length=2)
    ax.margins(x=0.12)
    fig.legend(loc="upper center", ncol=2, fontsize=7, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_twokey.pdf")
    fig.savefig(OUT / "fig_twokey.png", dpi=200)
    plt.close(fig)


def sweep_points(result, protocol, system, length=MAIN, key="false_per_min_open"):
    """[(percentile, mean false/min eyes open, mean commands done)] over the strictness settings."""
    out = []
    for percentile, rows in result["sweep"][length][protocol][system].items():
        out.append((float(percentile), mean_ci(values(rows, key))[0], mean_ci(values(rows, "success"))[0]))
    return sorted(out)


def figure_tradeoff(result, length=MAIN):
    """Commands carried out against unintended commands, as Key 1 is made stricter."""
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.45), sharey=True)
    marks = dict(alpha="o", bands_lr="s", ubm_lr="^", eegnet="D")
    for ax, protocol in zip(axes, ("B_calibrated", "A_to_B")):
        block = result["twokey"][length][protocol]
        for system in NAMES:
            points = sweep_points(result, protocol, system, length)
            ax.plot([p[1] for p in points], [p[2] for p in points], color=COLOURS[system], linewidth=1.2,
                    marker=marks[system], markersize=2.6, label=SHORT[system] + " → clench")
            default = [p for p in points if p[0] == 95][0]
            ax.plot(default[1], default[2], marker=marks[system], markersize=5.5, markerfacecolor="white",
                    markeredgecolor=COLOURS[system], markeredgewidth=1.0, linestyle="none")
        alone = (mean_ci(values(block["key2_only"], "false_per_min_open"))[0], mean_ci(values(block["key2_only"], "success"))[0])
        ax.plot(*alone, marker="x", color="#191919", markersize=5, linestyle="none", label="Clench only")
        ax.set_title(PROTOCOLS[protocol].replace("$\\rightarrow$", "→"), fontsize=7)
        ax.set_xlabel("Unintended commands/min,\neyes open")
        ax.set_xlim(0, 2.7)
        ax.set_ylim(0, 0.8)
        ax.grid(color="#e6e6e6", linewidth=0.4)
        ax.tick_params(length=2)
    axes[0].set_ylabel("Commands carried out")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, handlelength=1.6, columnspacing=0.8,
               handletextpad=0.4)
    fig.tight_layout(w_pad=0.5, rect=(0, 0, 1, 0.86))
    fig.savefig(OUT / "fig_tradeoff.pdf")
    fig.savefig(OUT / "fig_tradeoff.png", dpi=200)
    plt.close(fig)


def matched(result, protocol, target_system="alpha", length=MAIN, key="false_per_min_open"):
    """Commands done by each system when its strictness is set so that its mean false-command
    rate (eyes open) equals that of `target_system` at the default setting. Linear interpolation
    between the tested settings; None if the rate is outside the tested range."""
    target = [p for p in sweep_points(result, protocol, target_system, length, key) if p[0] == 95][0][1]
    out = {"rate": target}
    for system in NAMES:
        points = sorted((p[1], p[2]) for p in sweep_points(result, protocol, system, length, key))
        x, y = [p[0] for p in points], [p[1] for p in points]
        out[system] = float(np.interp(target, x, y)) if x[0] <= target <= x[-1] else None
    return out


def figure_clench(result):
    """Each participant's clench hit rate against the resting noise the clench must rise above."""
    plt = style()
    rows = [r for r in result["key2"].values() if r.get("sensitivity") is not None and "floor_uv2" in r]
    x, y = np.array([r["floor_uv2"] for r in rows]), np.array([r["sensitivity"] for r in rows])
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    ax.scatter(x, y, s=14, color=COLOURS["alpha"], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Resting 25–100 Hz power at the noisier ear electrode (µV²)")
    ax.set_ylabel("Cued clenches detected")
    ax.set_ylim(-0.05, 1.08)
    ax.tick_params(length=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_clench.pdf")
    fig.savefig(OUT / "fig_clench.png", dpi=200)
    plt.close(fig)


def main():
    from scipy.stats import spearmanr
    result = json.loads((HERE / "results" / "results.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    n, summary = Numbers(), ["# Two-key benchmark: summary of results.json", ""]
    env, data = result["environment"], result["data"]

    for key, name in (("participants", "APeople"), ("sessions", "ASessions"), ("in_lab", "AInLab"),
                      ("sessions_with_gaps", "AGapSessions")):
        n.add(name, data["A"][key])
    for key, name in (("minutes_closed", "AMinClosed"), ("minutes_open", "AMinOpen"), ("minutes_oddball", "AMinOddball"),
                      ("minutes_total", "AMinTotal")):
        n.add(name, data["A"][key], 0)
    n.add("BPeople", data["B"]["participants"]), n.add("BRecordings", data["B"]["recordings"])
    n.add("BCues", data["B"]["cues"]), n.add("BMinTotal", data["B"]["minutes_total"], 0)
    for task, count in data["B"]["per_task"].items():
        n.add(f"BCount{task}", count)
    for package, name in (("python", "VerPython"), ("numpy", "VerNumpy"), ("scipy", "VerScipy"),
                          ("scikit-learn", "VerSklearn"), ("torch", "VerTorch"), ("mne", "VerMne"),
                          ("universal-brain", "VerUbm"), ("braindecode", "VerBraindecode")):
        n.add(name, str(env[package]))
    for length, ms in result["encoder_ms"].items():
        n.add("EncoderMs" + {"1": "One", "2": "Two", "4": "Four"}[length], ms, 0)

    (OUT / "table_key1.tex").write_text(key1_table(result), encoding="utf-8")
    tests_tex, tests = key1_tests(result)
    (OUT / "table_key1_tests.tex").write_text(tests_tex, encoding="utf-8")
    (OUT / "table_key2.tex").write_text(key2_table(result), encoding="utf-8")
    (OUT / "table_length.tex").write_text(length_table(result), encoding="utf-8")
    for protocol in ("A_to_B", "B_calibrated"):
        (OUT / f"table_twokey_{protocol}.tex").write_text(twokey_table(result, protocol), encoding="utf-8")
    figure_key1(result), figure_twokey(result), figure_clench(result), figure_tradeoff(result)

    tag = dict(A_session="ASes", A_subject="ASub", B_calibrated="BCal", A_to_B="AToB")
    sys_tag = dict(alpha="Alpha", bands_lr="Bands", ubm_lr="Ubm", eegnet="Eegnet")
    summary += ["## Key 1, 2 s windows (mean [95 % CI] over participants)", ""]
    for protocol in PROTOCOLS:
        block = result["key1"][MAIN][protocol]
        n.add(f"N{tag[protocol]}", len(block["alpha"]))
        for system in NAMES:
            for key, short in (("auroc", "Auc"), ("balanced_accuracy", "Bacc"), ("sensitivity", "Sens"),
                               ("false_positive_rate", "Fpr"), ("false_per_min", "Fpm"), ("delay_s", "Delay"),
                               ("detected_10s", "Det")):
                stat = mean_ci(values(block[system], key))
                if stat:
                    n.add(f"{short}{tag[protocol]}{sys_tag[system]}", stat[0])
                    summary.append(f"- {protocol} {system} {key}: {fmt(stat, 3)} (n={stat[3]})")
            for kind in ("open", "oddball"):
                stat = mean_ci(values(block[system], "false_per_min_by", kind))
                if stat:
                    n.add(f"Fpm{kind.capitalize()}{tag[protocol]}{sys_tag[system]}", stat[0])
                    summary.append(f"- {protocol} {system} false/min during {kind}: {fmt(stat, 3)}")
    below = sum(v < 0.5 for v in values(result["key1"][MAIN]["A_session"]["alpha"], "auroc").values())
    n.add("AlphaBelowChance", int(below))
    summary.append(f"- people with raw-alpha AUROC below 0.5 in A_session: {below}")
    summary += ["", "## Key 1 tests on AUROC (UBM minus the other)", ""]
    for t in tests:
        name = f"{tag[t['protocol']]}{sys_tag[t['other']]}"
        n.add(f"Diff{name}", f"${t['diff']:+.3f}$"), n.add(f"P{name}", pmac(t["p"])), n.add(f"PHolm{name}", pmac(t["p_holm"]))
        n.add(f"Wins{name}", t["wins"]), n.add(f"Losses{name}", t["losses"])
        summary.append(f"- {t['protocol']} vs {t['other']}: diff {t['diff']:+.3f}, {t['wins']}/{t['losses']}, "
                       f"p={pfmt(t['p'])}, Holm {pfmt(t['p_holm'])}, n={t['n']}")
    # The same comparison on false proposals per eyes-open minute (lower is better).
    summary += ["", "## Key 1 tests on false proposals per eyes-open minute (UBM minus the other)", ""]
    for protocol in PROTOCOLS:
        block = result["key1"][MAIN][protocol]
        for other in OTHERS:
            t = paired(values(block[other], "false_per_min"), values(block["ubm_lr"], "false_per_min"))
            name = f"{tag[protocol]}{sys_tag[other]}"
            n.add(f"FpmDiff{name}", f"${t['diff']:+.2f}$"), n.add(f"FpmP{name}", pmac(t["p"]))
            summary.append(f"- {protocol} vs {other}: diff {t['diff']:+.3f}, lower/higher {t['losses']}/{t['wins']}, "
                           f"p={pfmt(t['p'])}, n={t['n']}")
            for key, short in (("sensitivity", "Sens"), ("balanced_accuracy", "Bacc")):
                t = paired(values(block[other], key), values(block["ubm_lr"], key))
                n.add(f"{short}Diff{name}", f"${t['diff']:+.2f}$"), n.add(f"{short}P{name}", pmac(t["p"]))
                summary.append(f"  - {key}: diff {t['diff']:+.3f}, {t['wins']}/{t['losses']}, p={pfmt(t['p'])}")

    rows = result["key2"]
    sens = values(rows, "sensitivity")
    stat = mean_ci(sens)
    floor = values(rows, "floor_uv2")
    who = sorted(set(sens) & set(floor))
    rho = spearmanr([floor[w] for w in who], [sens[w] for w in who])
    n.add("ClenchSens", stat[0]), n.add("ClenchSensLo", stat[1]), n.add("ClenchSensHi", stat[2])
    n.add("ClenchSensMedian", float(np.median(list(sens.values())))), n.add("ClenchN", stat[3])
    n.add("ClenchHigh", int(sum(v >= 0.9 for v in sens.values()))), n.add("ClenchLow", int(sum(v <= 0.2 for v in sens.values())))
    n.add("ClenchRho", float(rho.statistic)), n.add("ClenchRhoP", pmac(float(rho.pvalue)))
    quiet = [w for w in who if floor[w] < np.median([floor[x] for x in who])]
    n.add("ClenchSensQuiet", float(np.mean([sens[w] for w in quiet]))), n.add("ClenchQuietN", len(quiet))
    n.add("ClenchSensNoisy", float(np.mean([sens[w] for w in who if w not in quiet])))
    n.add("ClenchFloorMedian", float(np.median([floor[x] for x in who])), 0)
    n.add("ClenchDelay", float(np.median(list(values(rows, "delay_s").values()))))
    summary += ["", "## Key 2 (jaw clench)", "", f"- sensitivity {fmt(stat, 3)}, median {np.median(list(sens.values())):.2f}, n={stat[3]}",
                f"- >=0.9: {n.items['ClenchHigh']}, <=0.2: {n.items['ClenchLow']}",
                f"- Spearman noise floor vs sensitivity: rho={rho.statistic:.2f}, p={rho.pvalue:.4f}",
                f"- quieter half {n.items['ClenchSensQuiet']} vs noisier half {n.items['ClenchSensNoisy']} (median floor {n.items['ClenchFloorMedian']} uV^2)",
                f"- median delay {n.items['ClenchDelay']} s"]
    for key, title in ACTIVITIES.items():
        stat = mean_ci(values(rows, "false_per_min_by", key))
        n.add("ClenchFalse" + "".join(c for c in key.title() if c.isalpha()), stat[0])
        summary.append(f"- clench detections/min, {title}: {fmt(stat, 3)}")

    mode_tag = dict(key2_only="KTwo", alpha_key1_only="AlphaOnly", ubm_lr_key1_only="UbmOnly", bands_lr_key1_only="BandsOnly",
                    eegnet_key1_only="EegnetOnly", alpha="Alpha", bands_lr="Bands", ubm_lr="Ubm", eegnet="Eegnet")
    for protocol in ("A_to_B", "B_calibrated"):
        block = result["twokey"][MAIN][protocol]
        summary += ["", f"## Two keys, {protocol}, 2 s windows", ""]
        for mode in mode_tag:
            for key, short in (("success", "Succ"), ("false_per_min_open", "FaOpen"), ("false_per_min", "FaAll"),
                               ("false_per_min_open_still", "FaStill")):
                stat = mean_ci(values(block[mode], key))
                if stat:
                    n.add(f"{short}{tag[protocol]}{mode_tag[mode]}", stat[0])
                    summary.append(f"- {mode} {key}: {fmt(stat, 3)} (n={stat[3]})")
            for act in ACTIVITIES:
                stat = mean_ci(values(block[mode], "false_per_min_by", act))
                if stat:
                    summary.append(f"  - {mode} {act}: {fmt(stat, 3)}")
                    where = {"MVO:rest_open": "Rest", "MVO:move_open": "Turn"}.get(act)
                    if where:  # eyes open, head still or turning
                        n.add(f"{where}Rate{tag[protocol]}{mode_tag[mode]}", stat[0])
        for a, b, name in (("alpha", "ubm_lr", "UbmVsAlpha"), ("key2_only", "ubm_lr", "UbmVsKTwo"),
                           ("key2_only", "alpha", "AlphaVsKTwo"), ("bands_lr", "ubm_lr", "UbmVsBands"),
                           ("eegnet", "ubm_lr", "UbmVsEegnet"), ("key2_only", "eegnet", "EegnetVsKTwo"),
                           ("alpha", "eegnet", "EegnetVsAlpha")):
            for key, short in (("success", "Succ"), ("false_per_min_open", "FaOpen"), ("false_per_min", "FaAll"),
                               ("false_per_min_open_still", "FaStill")):
                t = paired(values(block[a], key), values(block[b], key))
                if t["diff"] is not None:
                    n.add(f"{short}Diff{tag[protocol]}{name}", f"${t['diff']:+.2f}$"), n.add(f"{short}P{tag[protocol]}{name}", pmac(t["p"]))
                    summary.append(f"- {b} minus {a}, {key}: {t['diff']:+.3f}, up/down {t['wins']}/{t['losses']}, p={pfmt(t['p'])}, n={t['n']}")
        # Totals over all participants: counts, not rates, for the eyes-open minutes.
        for mode in ("key2_only", "alpha", "bands_lr", "eegnet", "ubm_lr"):
            open_keys = [k for k in ACTIVITIES if k.split(":")[1].endswith("open")]
            count = sum(r["false"].get(k, 0) for r in block[mode].values() for k in open_keys)
            minutes = sum(r["minutes"].get(k, 0) for r in block[mode].values() for k in open_keys)
            n.add(f"OpenCount{tag[protocol]}{mode_tag[mode]}", int(count)), n.add(f"OpenMinutes{tag[protocol]}", minutes, 0)
            still = [k for k in open_keys if "move" not in k]
            n.add(f"StillCount{tag[protocol]}{mode_tag[mode]}", int(sum(r["false"].get(k, 0) for r in block[mode].values() for k in still)))
            n.add(f"StillMinutes{tag[protocol]}", sum(r["minutes"].get(k, 0) for r in block[mode].values() for k in still), 0)
            if mode != "key2_only":
                alone = sum(r["false"].get(k, 0) for r in block["key2_only"].values() for k in open_keys)
                n.add(f"OpenCut{tag[protocol]}{mode_tag[mode]}", 100 * (1 - count / alone), 0)
                # and the other way round: what the clench removes from Key 1's own commands
                own = sum(r["false"].get(k, 0) for r in block[f"{mode}_key1_only"].values() for k in open_keys)
                n.add(f"OwnCount{tag[protocol]}{mode_tag[mode]}", int(own))
                n.add(f"OwnCut{tag[protocol]}{mode_tag[mode]}", 100 * (1 - count / own), 0)
                summary.append(f"- {mode} without the clench: {own} unintended commands, eyes open; the clench removes {100 * (1 - count / own):.0f} %")
            hits, cues = sum(r["hits"] for r in block[mode].values()), sum(r["cues"] for r in block[mode].values())
            n.add(f"HitPct{tag[protocol]}{mode_tag[mode]}", 100 * hits / cues, 0)
            n.add(f"Hits{tag[protocol]}{mode_tag[mode]}", int(hits)), n.add(f"Cues{tag[protocol]}", int(cues))
            # people behind the commands (a clench recording) and behind the eyes-open rates
            n.add(f"CuePeople{tag[protocol]}", sum(bool(r["cues"]) for r in block[mode].values()))
            n.add(f"OpenPeople{tag[protocol]}", sum(any(k in r["minutes"] for k in open_keys) for r in block[mode].values()))
            summary.append(f"- {mode}: {count} unintended commands in {minutes:.0f} eyes-open minutes; {hits}/{cues} commands done")

        m = matched(result, protocol)
        n.add(f"MatchRate{tag[protocol]}", m["rate"])
        summary.append(f"- at alpha's default false rate ({m['rate']:.2f}/min eyes open): commands done " +
                       ", ".join(f"{s} {m[s]:.3f}" if m[s] is not None else f"{s} out of range" for s in NAMES))
        ms = matched(result, protocol, key="false_per_min_open_still")
        summary.append(f"- head still only, at alpha's default rate ({ms['rate']:.2f}/min): commands done " +
                       ", ".join(f"{s} {ms[s]:.3f}" if ms[s] is not None else f"{s} out of range" for s in NAMES))
        for system in NAMES:
            summary.append(f"  - still sweep {system}: " + "; ".join(f"p{p:g}: {f:.2f}/min, {d:.2f}" for p, f, d in sweep_points(result, protocol, system, key="false_per_min_open_still")))
            if ms[system] is not None:
                n.add(f"MatchStill{tag[protocol]}{sys_tag[system]}", ms[system])
            if m[system] is not None:
                n.add(f"Match{tag[protocol]}{sys_tag[system]}", m[system])
            summary.append(f"  - sweep {system}: " + "; ".join(f"p{p:g}: {f:.2f}/min, {d:.2f}" for p, f, d in sweep_points(result, protocol, system)))
    summary += ["", "## Window length (AUROC means)", ""]
    for length in result["key1"]:
        for protocol in PROTOCOLS:
            cells = ", ".join(f"{s} {fmt(mean_ci(values(result['key1'][length][protocol][s], 'auroc')), 3, False)}" for s in NAMES)
            summary.append(f"- {length} s, {protocol}: {cells}")
    summary += ["", f"Encoder ms per window: {result['encoder_ms']}", "", f"Environment: {env}", f"Data: {data}"]
    (OUT / "numbers.tex").write_text(n.tex(), encoding="utf-8")
    (HERE / "results" / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
