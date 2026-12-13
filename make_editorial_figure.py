"""Plot exact gap-additive and buffered CDRs on the same saved predictors.

The completion-time budget does not bound individual packet holding times.
In particular, buffered CDR at zero budget need not equal the clean TPR.
Only original-split, three-forest-seed summaries are plotted. The full raw
results are checked against summary counts before any figure is written.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results" / ".matplotlib"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
INPUTS = {}
BUDGETS = [0, 10000, 50000, 100000, 200000, 500000, 1000000]
SEEDS = [17, 29, 43]
BLUE, ORANGE = "#0072B2", "#D55E00"


def load(relative):
    path = ROOT / relative
    raw = path.read_bytes()
    INPUTS[relative] = hashlib.sha256(raw).hexdigest()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines()]
    return json.loads(raw)


def main():
    summaries = load("results/editorial/buffering_summary.json")["summaries"]
    selected = [s for s in summaries if s["split"] == 0]
    assert len(selected) == 12
    for summary in selected:
        key = summary["key"]
        rawpath = f"results/editorial/{key}.jsonl"
        raw = load(rawpath)
        assert INPUTS[rawpath] == summary["records_sha256"], key
        malicious = [r for r in raw if r["label"]]
        assert len(malicious) == summary["malicious"]
        assert sum(r["clean"] for r in malicious) == summary["clean_detected"]
        for budget in BUDGETS:
            for method in ["gap_radius", "buffered_radius"]:
                assert sum(r[method] > budget for r in malicious) == summary["curves"][str(budget)][method]
            assert summary["curves"][str(budget)]["buffered_radius"] <= summary["curves"][str(budget)]["gap_radius"]
        assert summary["curves"]["0"]["gap_radius"] == summary["clean_detected"]
        # A zero terminal delay can still accompany positive holding time.
        assert summary["clean_detected"] - summary["curves"]["0"]["buffered_radius"] == summary["zero_cost_evasions_of_clean_detected"]

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.2,
        "axes.titlesize": 9, "axes.labelsize": 8.3,
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
        "legend.fontsize": 7.7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .6,
        "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55))
    fig.subplots_adjust(left=.075, right=.99, bottom=.28, top=.87, wspace=.24)
    plotted = {}
    for ax, dataset, label, panel in zip(axes, ["CICDOH20", "TIISSRC23"], ["CIC-DoH", "TII"], ["a", "b"]):
        plotted[dataset] = {}
        for timeout, color in [(100000, BLUE), (5000000, ORANGE)]:
            rows = sorted([s for s in selected if s["dataset"] == dataset and s["tau"] == timeout], key=lambda s: s["seed"])
            assert [r["seed"] for r in rows] == SEEDS
            assert len(set(r["malicious"] for r in rows)) == 1
            clean = np.array([100*r["clean_detected"]/r["malicious"] for r in rows])
            plotted[dataset][str(timeout)] = {
                "seeds": SEEDS, "malicious_per_seed": rows[0]["malicious"],
                "clean_counts": [r["clean_detected"] for r in rows],
                "clean_tpr_mean": float(clean.mean()), "clean_tpr_sample_sd": float(clean.std(ddof=1)),
                "clean_fpr_mean": float(np.mean([100*r["false_positives"]/r["benign"] for r in rows])),
            }
            for method, style, marker, face, width in [
                ("gap_radius", "-", "o", color, 1.5),
                ("buffered_radius", "--", "s", "none", 1.4),
            ]:
                counts = np.array([[r["curves"][str(b)][method] for b in BUDGETS] for r in rows])
                rates = 100*counts / rows[0]["malicious"]
                mean, sd = rates.mean(0), rates.std(0, ddof=1)
                plotted[dataset][str(timeout)][method] = {
                    "counts_by_seed": counts.tolist(), "cdr_mean": mean.tolist(), "cdr_sample_sd": sd.tolist(),
                }
                ax.plot(np.array(BUDGETS)/1000, mean, color=color, linestyle=style,
                        marker=marker, markerfacecolor=face, markersize=3.5 if method=="gap_radius" else 4.1,
                        linewidth=width, zorder=3)
                # Show seed dispersion at the prespecified 100 ms comparison,
                # avoiding opaque bands where the 5 s curves coincide exactly.
                k = BUDGETS.index(100000)
                ax.errorbar(100, mean[k], yerr=sd[k], fmt="none", ecolor=color,
                            capsize=2.5, elinewidth=.8, zorder=2)
            ax.plot(0, clean.mean(), marker="D", markersize=6.1, markerfacecolor="none",
                    markeredgecolor="black", markeredgewidth=.9, linestyle="none", zorder=5)
        ax.set_xscale("symlog", linthresh=10, linscale=.65)
        ax.set_xlim(-.65, 1150)
        ax.set_xticks([0, 10, 100, 1000], ["0", "10", "100", "1000"])
        ax.set_ylim(-3, 104); ax.set_yticks([0,20,40,60,80,100])
        ax.grid(axis="y", color="#dddddd", linewidth=.45, zorder=0)
        ax.set_xlabel("Completion-delay budget (ms)")
        ax.set_title(f"({panel}) {label}; same 12-feature forests", loc="left", pad=6)
        if dataset == "CICDOH20":
            ax.text(.97,.80,"5 s: both curves remain at 100%", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5)
        else:
            ax.text(.97,.93,"5 s: gap and buffered curves coincide", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.4)
    axes[0].set_ylabel("Certified detection (%)")
    handles = [
        Line2D([],[],color=BLUE,lw=1.5,label=r"$\tau=100$ ms"),
        Line2D([],[],color=ORANGE,lw=1.5,label=r"$\tau=5$ s"),
        Line2D([],[],color="black",marker="o",ms=3.5,lw=1.5,label="Gap-additive"),
        Line2D([],[],color="black",marker="s",mfc="none",ms=4.1,lw=1.4,ls="--",label="Buffered"),
        Line2D([],[],color="black",marker="D",mfc="none",ms=5.2,ls="none",label="Clean TPR"),
    ]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.005),ncol=5,
               frameon=False,handlelength=1.7,columnspacing=1.3,handletextpad=.5)
    for suffix in ["pdf", "png"]:
        fig.savefig(OUT/f"editorial_extensions.{suffix}",dpi=240,bbox_inches="tight",pad_inches=.03)
    plt.close(fig)
    data = {
        "budget_us": BUDGETS,
        "interpretation": "Means of three forest seeds on each original grouped split. Same fitted 12-feature predictors under nested gap-additive/ordered-buffering actions; curves differ in action set, not classifier. Buffering bounds only final-packet completion inflation, not individual holding. Buffered CDR(0) need not equal clean TPR. Error bars at B=100ms are sample SD over forest seeds, not confidence intervals. Connecting lines guide the eye.",
        "source_sha256": INPUTS, "plotted_series": plotted,
    }
    (OUT/"editorial_extensions_data.json").write_text(json.dumps(data,indent=2)+"\n")
    manuscript_images = ROOT.parent / "images"
    if manuscript_images.is_dir():
        for suffix in ["pdf", "png"]:
            shutil.copyfile(OUT/f"editorial_extensions.{suffix}", manuscript_images/f"editorial_extensions.{suffix}")
    print("Wrote figures/editorial_extensions.pdf/png and verified plotted-data provenance.")


if __name__ == "__main__":
    main()
