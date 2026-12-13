"""Generate model-control and comparator figures from per-transcript results.

Run from any directory with Python 3 and numpy/matplotlib. No model fitting,
attack generation, network activity, or modification of scientific records.
"""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "matplotlib"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PKG = ROOT
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
SOURCES = {}
SERIES = {}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.1,
    "axes.titlesize": 9.0, "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
    "legend.fontsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.3, "lines.markersize": 3.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "text.color": "black", "axes.labelcolor": "black",
    "xtick.color": "black", "ytick.color": "black",
    "savefig.facecolor": "white",
})
BLUE, ORANGE, TEAL, GREY = "#0072B2", "#D55E00", "#009E73", "#777777"


def read(relative):
    p = PKG / relative
    data = p.read_bytes()
    SOURCES[relative] = hashlib.sha256(data).hexdigest()
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in data.splitlines()]
    return json.loads(data)


def finish(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUT / (name + ".png"), dpi=210, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def axis_percent(ax, ymax=103):
    ax.set_ylim(-3, ymax)
    ax.set_yticks(np.arange(0, ymax, 20))
    ax.grid(axis="y", color="#dddddd", linewidth=0.45, zorder=0)


def timeout_figure():
    taus = [100000,150000,200000,250000,300000,500000,750000,
            1000000,5000000,15000000,30000000,60000000,120000000]
    budgets = [100000,500000,1000000]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.33))
    fig.subplots_adjust(left=.065, right=.995, bottom=.29, top=.88, wspace=.31)
    plot_data = {}
    for panel, policy in enumerate(["refit", "frozen"]):
        ax = axes[panel]
        summaries = [read(f"results/revision/TIISSRC23_s0_rf_17_{'refit' if t==100000 else policy}_{t}.summary.json") for t in taus]
        assert all(d["malicious"] == 361 for d in summaries)
        for b, col, marker in zip(budgets, [BLUE, ORANGE, TEAL], ["o", "s", "^"]):
            y = [100*d["curves"][str(b)]["radius"]/d["malicious"] for d in summaries]
            ax.plot(np.array(taus)/1e6, y, color=col, marker=marker, label=f"B = {b/1000:g} ms", clip_on=False)
            plot_data[f"{policy}_{b}"] = y
        ax.set_title("(a) Refit at each timeout" if panel==0 else "(b) Frozen at 100 ms", loc="left", pad=5)
        ax.set_xscale("log")
        ax.set_xlim(.09, 140)
        ax.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.set_xlabel("Idle timeout (s)")
        axis_percent(ax)
    axes[0].set_ylabel("Exact CDR (%)")
    inventory = read("results/revision/segmentation_inventory.json")
    ax = axes[2]
    for ds, label, col, marker in [("TIISSRC23", "TII", BLUE, "o"), ("CICDOH20", "CIC-DoH", ORANGE, "s")]:
        counts = [inventory[ds]["timeouts"][str(t)]["test"]["original_cuts"] for t in taus]
        ax.plot(np.array(taus)/1e6, counts, color=col, marker=marker, label=label, clip_on=False)
        plot_data[ds+"_test_cuts"] = counts
    ax.set_title("(c) Original test-set cuts", loc="left", pad=5)
    ax.set_xscale("log"); ax.set_xlim(.09, 140)
    ax.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xlabel("Idle timeout (s)"); ax.set_ylabel("Number of cuts")
    ax.set_ylim(-15, 510); ax.set_yticks([0, 250, 500]); ax.grid(axis="y", color="#dddddd", linewidth=.45)
    ax.legend(loc="upper right", frameon=False, handlelength=1.4, borderaxespad=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower left", bbox_to_anchor=(.06,-.008), frameon=False, columnspacing=1.4)
    plot_data["timeout_us"] = taus
    SERIES["revision_timeout_control"] = plot_data
    finish(fig, "revision_timeout_control")


def attack_figure():
    learned = read("results/revision_learned/records.jsonl")
    learned_budgets = [10000,50000,100000,200000,500000,1000000]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.38))
    fig.subplots_adjust(left=.075, right=.99, bottom=.32, top=.87, wspace=.25)
    output = {}
    for ax, tau, panel in zip(axes,[100000,5000000],["a","b"]):
        exact = read(f"results/revision/TIISSRC23_s0_rf_17_refit_{tau}.jsonl")
        original = read(f"recorded_results/TIISSRC23_{tau}_17_standard.jsonl")
        by_id = {x["id"]:x for x in original}
        for x in exact:
            for field in ["label", "clean", "radius", "fixed_radius"]:
                assert x[field] == by_id[x["id"]][field], (tau,x["id"],field)
        mal = [x for x in exact if x["label"]]
        assert len(mal) == 361
        # Plot exact step functions at all observed cost breakpoints, not a
        # smoothed curve through a handful of budget measurements.
        max_b = 1000000 if tau == 100000 else 20000000
        all_costs = {10000,max_b}
        for field in ["radius", "fixed_radius"]:
            all_costs.update(x[field] for x in mal if 10000 <= x[field] <= max_b)
        bx = np.array(sorted(all_costs))
        for field,col,style,label in [
            ("radius",BLUE,"-","Exact certificate"),
            ("fixed_radius",GREY,":","Fixed-partition certificate")]:
            vals = [100*np.mean([x[field]>int(b) for x in mal]) for b in bx]
            ax.step(bx/1000,vals,where="post",color=col,linestyle=style,label=label)
            output[f"{tau}_{field}"] = {"budget_us":bx.tolist(),"percent":vals}
        search = read(f"recorded_results/baselines_TIISSRC23_{tau}.jsonl")
        search = [x for x in search if x["label"]]
        ratios = [.1,.5,1,2,4]
        sb = [int(tau*r) for r in ratios]
        sy = [100*np.mean([not x["search"][str(r)]["evaded"] for x in search]) for r in ratios]
        assert all(y+1e-8 >= 100*np.mean([x["radius"]>b for x in mal]) for b,y in zip(sb,sy))
        # Preserve the recorded native budget grid of the randomized baseline.
        ax.plot(np.array(sb)/1000,sy,color=TEAL,marker="s",linestyle="--",label="Random search (empirical)")
        ly=[];sd=[]
        for b in learned_budgets:
            rates=[]
            for seed in [17,29,43]:
                sel=[x for x in learned if x["label"] and x["tau"]==tau and x["seed"]==seed and x["budget_us"]==b]
                assert len(sel)==361
                rates.append(100*np.mean([x["remains_detected"] for x in sel]))
                assert rates[-1]+1e-8 >= 100*np.mean([x["radius"]>b for x in mal])
            ly.append(float(np.mean(rates)));sd.append(float(np.std(rates,ddof=1)))
        ax.errorbar(np.array(learned_budgets)/1000,ly,yerr=sd,color=ORANGE,marker="^",linestyle="-.",capsize=2,label="TANTRA adaptation (empirical)")
        output[f"{tau}_search"]={"budget_us":sb,"percent":sy}
        output[f"{tau}_learned"]={"budget_us":learned_budgets,"percent":ly,"sample_sd_3_seeds":sd}
        ax.set_xscale("log");ax.set_xlim(9,max_b/1000*1.12)
        ticks=[10,100,1000] if tau==100000 else [10,100,1000,10000]
        ax.set_xticks(ticks,[str(t) for t in ticks])
        ax.set_xlabel("Absolute delay budget (ms)")
        axis_percent(ax)
        tpr=100*np.mean([x["clean"] for x in mal]);fpr=100*np.mean([x["clean"] for x in exact if not x["label"]])
        ax.set_title(f"({panel}) TII; timeout {tau/1000:g} ms",loc="left",pad=5)
        ax.text(.98,1.0,f"Clean TPR {tpr:.1f}%; FPR {fpr:.2f}%",transform=ax.transAxes,ha="right",va="top",fontsize=7.3)
    axes[0].set_ylabel("Detection (%)")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=2,loc="lower center",bbox_to_anchor=(.52,-.025),frameon=False,columnspacing=2.0,handlelength=2.1)
    SERIES["revision_attack_comparison"]=output
    finish(fig,"revision_attack_comparison")


def certta_figure():
    summaries=read("results/revision_external_summary.json")
    budgets=[10000,50000,100000,200000,500000,1000000]
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.45))
    fig.subplots_adjust(left=.075,right=.99,bottom=.30,top=.87,wspace=.25)
    output={}
    for ax,tau,panel in zip(axes,[100000,5000000],["a","b"]):
        for beta,col in [(40,BLUE),(250,ORANGE)]:
            for adapter,style,marker,label in [("idle_monitor","-","o","Exporter-aware"),("one_record","--","s","One-record")]:
                ds=[x for x in summaries if x["dataset"]=="TIISSRC23" and x["tau_us"]==tau and x["beta_ms"]==beta and x["adapter"]==adapter]
                assert len(ds)==1
                d=ds[0];ys=[100*d["budgets"][str(b)]["certified_detection"] for b in budgets]
                intervals=np.array([d["budgets"][str(b)]["conditional_group_bootstrap95"] for b in budgets])*100
                ax.plot(np.array(budgets)/1000,ys,color=col,linestyle=style,marker=marker,markerfacecolor="white" if adapter=="one_record" else col,label=f"{label}, $\\beta$ = {beta} ms",zorder=3)
                # Full intervals are saved; show two selected budget positions
                # to keep coincident adapter curves legible at publication scale.
                for idx in [2,4]:
                    y=ys[idx];lo,hi=intervals[idx]
                    assert lo-1e-8<=y<=hi+1e-8
                    ax.errorbar(budgets[idx]/1000,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],fmt="none",ecolor=col,capsize=2,elinewidth=.65,zorder=2)
                output[f"{tau}_{beta}_{adapter}"]={"budget_us":budgets,"percent":ys,"conditional_group_bootstrap95":intervals.tolist(),"smoothed_empirical_tpr":d["smoothed_empirical_tpr"],"smoothed_empirical_fpr":d["smoothed_empirical_fpr"]}
        ax.set_xscale("log");ax.set_xlim(9,1120);ax.set_xticks([10,100,1000],["10","100","1000"])
        ax.set_xlabel("Absolute delay budget (ms)")
        ax.set_title(f"({panel}) TII; timeout {tau/1000:g} ms",loc="left",pad=5)
        axis_percent(ax,73)
        if tau==100000:
            annotation="Smoothed TPR / FPR:\nExporter, $\\beta$ = 250 ms: 16.1% / 30.8%\nOther three settings: 0% / 0%"
        else:
            annotation="All four settings:\nTPR 54.8%; FPR 0%\nAdapter curves coincide"
        ax.text(.025,.965 if tau==100000 else .49,annotation,transform=ax.transAxes,ha="left",va="top",fontsize=7.2,linespacing=1.25)
    axes[0].set_ylabel("Smoothed-predictor CDR (%)")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=2,loc="lower center",bbox_to_anchor=(.52,-.025),frameon=False,columnspacing=2.3,handlelength=2.2)
    SERIES["revision_certta_adapters"]=output
    finish(fig,"revision_certta_adapters")


if __name__=="__main__":
    timeout_figure()
    attack_figure()
    certta_figure()
    (OUT/"revision_figure_data.json").write_text(json.dumps({"source_sha256":SOURCES,"series":SERIES},indent=2))
    print("Wrote three revision figures as PDF/PNG and their numeric provenance.")
