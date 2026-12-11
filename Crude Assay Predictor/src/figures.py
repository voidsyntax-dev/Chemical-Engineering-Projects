"""Draw the figures used in the README and report.

Usage:  python figures.py [data folder]
Writes: figures/*.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

OUT = os.path.join(C.HERE, "figures")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#a8a8a8"
INK, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight",
})

SLATES = ["Any crudes", "Similar crudes (within 3 API)"]
SLATE_TITLES = {"Any crudes": "Five very different crudes",
                "Similar crudes (within 3 API)": "Five similar crudes"}


def result(name):
    return pd.read_csv(os.path.join(C.RESULTS, name + ".csv"))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)


def model_comparison():
    t = result("model_comparison").sort_values("yield_error_wt_pct", ascending=False)
    t = t[t.model != "Average crude"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = [BLUE if m == "Ensemble" else GREY for m in t.model]
    ax.barh(t.model, t.yield_error_wt_pct, color=colors, height=0.65)
    for y, v in enumerate(t.yield_error_wt_pct):
        ax.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
    average = result("model_comparison").set_index("model").yield_error_wt_pct["Average crude"]
    ax.set_title("Average error in predicted cut yields, on unseen crudes")
    ax.set_xlabel(f"wt% of crude (lower is better). Guessing an average crude: {average:.1f}")
    ax.grid(axis="y", visible=False)
    save(fig, "1_model_comparison")


def predicted_vs_true(data_dir):
    df = C.load(data_dir)
    z = np.load(os.path.join(data_dir, "predictions.npz"))
    panels = ["diesel_yield_wt", "residue_yield_wt", "vgo_sulfur_wt"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, name in zip(axes, panels):
        j = C.TARGETS.index(name)
        t, p = df[name].to_numpy(float), z["pred"][:, j]
        ok = ~np.isnan(t)
        err = np.vstack([np.clip(p - z["lo80"][:, j], 0, None), np.clip(z["hi80"][:, j] - p, 0, None)])
        ax.errorbar(t[ok], p[ok], yerr=err[:, ok], fmt="o", ms=3.5, color=BLUE, ecolor="#b9d3f2",
                    elinewidth=0.8, mew=0)
        top = max(np.nanmax(t), p.max()) * 1.05
        ax.plot([0, top], [0, top], color=MUTED, lw=1, ls="--")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(C.LABELS[name] + " (wt%)")
        ax.set_xlabel("measured")
    axes[0].set_ylabel("predicted from 4 cheap tests")
    fig.suptitle("Predicted against measured, with 80% error bars (each crude unseen by its model)",
                 x=0.01, ha="left", y=1.04, fontsize=11)
    save(fig, "2_predicted_vs_measured")


def decision_loss():
    t = result("decision_summary")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True, sharex=True)
    names = {"No prediction: buy the biggest discount": "No prediction",
             "API-gravity correlation": "API-gravity rule",
             "Nearest neighbours": "Nearest neighbours",
             "ML prediction": "ML prediction",
             "ML, averaged over its error bars": "ML + error bars",
             "ML + simulated distillation": "ML + distillation test"}
    for ax, slate in zip(axes, SLATES):
        g = t[t.slate == slate].set_index("rule").loc[list(names)]
        y = np.arange(len(g))[::-1]
        colors = [AQUA if "distillation" in n else BLUE if "ML" in n else GREY for n in names]
        ax.barh(y, g.mean_loss_usd_bbl, color=colors, height=0.65)
        for yy, loss, right in zip(y, g.mean_loss_usd_bbl, g.right_choice_pct):
            ax.text(loss + 0.01, yy, f"${loss:.2f}  ({right:.0f}% right)", va="center", fontsize=8.5)
        ax.set_yticks(y, [names[n] for n in names])
        ax.set_title(SLATE_TITLES[slate])
        ax.set_xlabel("money lost per barrel by buying the wrong crude ($)")
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0, t.mean_loss_usd_bbl.max() * 1.55)
    fig.tight_layout(w_pad=2)
    save(fig, "3_cost_of_wrong_choice")


def wrong_by_gap():
    t = result("decision_by_gap")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for slate, color in zip(SLATES, (BLUE, ORANGE)):
        g = t[t.slate == slate]
        ax.plot(g.gap_between_best_two_usd_bbl, g.wrong_choice_pct, marker="o", ms=6, lw=2, color=color,
                label=SLATE_TITLES[slate])
    ax.set_ylim(0, None)
    ax.set_title("How often prediction error flips the purchase")
    ax.set_xlabel("true margin gap between the best and second-best crude ($/bbl)")
    ax.set_ylabel("wrong crude chosen (%)")
    ax.legend()
    save(fig, "4_flips_by_gap")


def triage():
    t = result("decision_triage")
    names = {"Pick by expected loss": "chosen using the error bars", "Pick at random": "chosen at random"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, slate in zip(axes, SLATES):
        for (method, label), color in zip(names.items(), (BLUE, ORANGE)):
            g = t[(t.slate == slate) & (t.method == method)]
            ax.plot(g.lab_assay_share_pct, g.mean_loss_usd_bbl, lw=2, color=color, label=label)
        ax.set_title(SLATE_TITLES[slate])
        ax.set_xlabel("share of decisions sent for a full lab assay (%)")
        shown = t[t.method.isin(names)].mean_loss_usd_bbl
        ax.set_ylim(0, shown.max() * 1.08)
        ax.set_xlim(0, 100)
    axes[0].set_ylabel("money still lost per barrel ($)")
    axes[0].legend(title="Which decisions to test")
    fig.tight_layout(w_pad=2)
    save(fig, "5_which_to_test_in_lab")


def confidence():
    t = result("decision_confidence")
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 100], [0, 100], color=MUTED, ls="--", lw=1)
    for slate, color in zip(SLATES, (BLUE, ORANGE)):
        g = t[(t.slate == slate) & (t.decisions >= 30)]
        ax.plot(g.stated_confidence_pct, g.actually_right_pct, marker="o", ms=6, lw=2, color=color,
                label=SLATE_TITLES[slate])
    ax.set_xlim(20, 100)
    ax.set_ylim(20, 100)
    ax.set_title("Can the confidence figure be trusted?")
    ax.set_xlabel("model says it is this sure of its pick (%)")
    ax.set_ylabel("pick was actually right (%)")
    ax.legend(loc="upper left")
    save(fig, "6_confidence_check")


def main(data_dir):
    os.makedirs(OUT, exist_ok=True)
    model_comparison()
    predicted_vs_true(data_dir)
    decision_loss()
    wrong_by_gap()
    triage()
    confidence()
    print("figures written to", OUT)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
