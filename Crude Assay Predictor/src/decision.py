"""When does a prediction error change which crude gets bought?

A buyer is offered five crudes. Each offer has a price. The buyer picks the one
with the largest margin (worth to the refinery minus price). We make that choice
twice, once with the true assay and once with the predicted one, over thousands
of price scenarios, and count how often they differ and what it costs.

Every predicted assay comes from a model that never saw that crude.

Offered prices follow what a market can see cheaply (a straight-line fit of
value on API gravity and sulfur, refitted in every scenario) plus a random
premium or discount for each offer.

Usage:  python decision.py [data folder]
Writes: results/decision_*.csv
"""
import hashlib
import os
import sys

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
import distillation
from refinery import BASE_PRICES, barrels_per_tonne, value_per_tonne

N_SCENARIOS = 200
SLATES_PER_SCENARIO = 30
SLATE_SIZE = 5
N_SAMPLES = 40
OFFER_NOISE = 1.0          # $/bbl, standard deviation of premium or discount
NOISE_CHECK = [0.5, 1.0, 2.0]
CARGO_BBL = 2_000_000      # one very large crude carrier
API_RANGE = (20, 45)       # crudes this refinery could plausibly run


def price_scenario(rng, base=BASE_PRICES):
    level = rng.uniform(0.8, 1.2)
    p = {k: v * level * np.exp(rng.normal(0, 0.06)) for k, v in base.items()}
    p["fo_high_s"] *= np.exp(rng.normal(0, 0.06))   # sour-product discount swings more
    return p


def values(assays, prices, bbl):
    """$/bbl for an array of assays shaped (..., crude, 9)."""
    flat = assays.reshape(-1, assays.shape[-1])
    v = np.array([value_per_tonne(a, prices) for a in flat])
    return v.reshape(assays.shape[:-1]) / bbl


def scenario_values(seed, assay_sets, samples, bbl):
    prices = price_scenario(np.random.default_rng(seed))
    out = {name: values(a, prices, bbl) for name, a in assay_sets.items()}
    out["samples"] = values(samples, prices, bbl)
    return out


def solve_all(data_dir, assay_sets, samples, bbl):
    """Run the refinery model for every scenario, reusing saved answers if nothing changed."""
    digest = hashlib.sha256()
    for a in list(assay_sets.values()) + [samples, bbl]:
        digest.update(np.ascontiguousarray(a).tobytes())
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "refinery.py"), "rb") as f:
        digest.update(f.read())
    digest.update(repr(N_SCENARIOS).encode())
    cache = os.path.join(data_dir, f"refinery_values_{digest.hexdigest()[:12]}.joblib")
    if os.path.exists(cache):
        print("using saved refinery results", flush=True)
        return joblib.load(cache)

    # one thread per worker, otherwise the workers fight over the processor
    out = Parallel(n_jobs=max(1, (os.cpu_count() or 2) // 2), verbose=5)(
        delayed(scenario_values)(1000 + s, assay_sets, samples, bbl) for s in range(N_SCENARIOS))
    joblib.dump(out, cache, compress=3)
    return out


def make_slates(rng, api, groups, similar):
    """Pick five different crudes. 'similar' keeps them within 3 API of each other."""
    n = len(api)
    while True:
        pool = np.arange(n)
        if similar:
            anchor = rng.integers(n)
            pool = np.where(np.abs(api - api[anchor]) <= 3)[0]
        pool = rng.permutation(pool)
        slate, seen = [], set()
        for i in pool:
            if groups[i] not in seen:
                slate.append(i)
                seen.add(groups[i])
            if len(slate) == SLATE_SIZE:
                return np.array(slate)


def main(data_dir):
    df = C.load(data_dir)
    z = np.load(os.path.join(data_dir, "predictions.npz"))
    keep = np.where(df.api.between(*API_RANGE))[0]
    d = df.iloc[keep].reset_index(drop=True)
    truth = np.nan_to_num(d[C.TARGETS].to_numpy(float))  # blank = cut too small to measure
    pred = z["pred"][keep]
    ny = len(C.YIELDS)
    assay_sets = {
        "true": truth,
        "ml": pred,
        "knn": z["base_knn"][keep],
        "api": z["base_api"][keep],
        "distill": distillation.cross_validated(df)[keep],   # optional fifth test
        # for "which property matters": ML prediction with one half made perfect
        "perfect_yields": np.hstack([truth[:, :ny], pred[:, ny:]]),
        "perfect_sulfur": np.hstack([pred[:, :ny], truth[:, ny:]]),
    }
    samples = z["samples"][:N_SAMPLES][:, keep]
    api, sulfur, groups = d.api.to_numpy(), d.sulfur_wt.to_numpy(), d.group.to_numpy()
    bbl = barrels_per_tonne(api)
    print(f"{len(d)} crudes with API {API_RANGE[0]}-{API_RANGE[1]}; {N_SCENARIOS} price scenarios", flush=True)

    all_values = solve_all(data_dir, assay_sets, samples, bbl)
    print("refinery model solved", flush=True)

    design = np.column_stack([np.ones(len(d)), api, sulfur])

    def run(noise, similar):
        rng = np.random.default_rng(7 + similar)
        rows = []
        for s, v in enumerate(all_values):
            market = design @ np.linalg.lstsq(design, v["true"], rcond=None)[0]
            for _ in range(SLATES_PER_SCENARIO):
                slate = make_slates(rng, api, groups, similar)
                price = market[slate] + rng.normal(0, noise, SLATE_SIZE)
                margin = v["true"][slate] - price
                best = int(np.argmax(margin))
                ordered = np.sort(margin)
                sm = v["samples"][:, slate] - price            # (samples, 5)
                choices = {
                    "No prediction: buy the biggest discount": int(np.argmin(price - market[slate])),
                    "API-gravity correlation": int(np.argmax(v["api"][slate] - price)),
                    "Nearest neighbours": int(np.argmax(v["knn"][slate] - price)),
                    "ML prediction": int(np.argmax(v["ml"][slate] - price)),
                    "ML, averaged over its error bars": int(np.argmax(sm.mean(axis=0))),
                    "ML + simulated distillation": int(np.argmax(v["distill"][slate] - price)),
                    "perfect_yields": int(np.argmax(v["perfect_yields"][slate] - price)),
                    "perfect_sulfur": int(np.argmax(v["perfect_sulfur"][slate] - price)),
                }
                pick = choices["ML, averaged over its error bars"]
                winners = np.argmax(sm, axis=1)
                row = {
                    "scenario": s,
                    "gap": ordered[-1] - ordered[-2],
                    "confidence": np.mean(winners == pick),
                    # what the buyer expects to lose by not knowing the truth
                    "expected_loss": np.mean(sm.max(axis=1) - sm[:, pick]),
                }
                for name, c in choices.items():
                    row["wrong|" + name] = c != best
                    row["loss|" + name] = margin[best] - margin[c]
                rows.append(row)
        return pd.DataFrame(rows)

    os.makedirs(C.RESULTS, exist_ok=True)

    def save(table, name):
        table.round(4).to_csv(os.path.join(C.RESULTS, f"decision_{name}.csv"), index=False)

    rules = ["No prediction: buy the biggest discount", "API-gravity correlation", "Nearest neighbours",
             "ML prediction", "ML, averaged over its error bars", "ML + simulated distillation"]
    summary, sensitivity, by_property, triage, calibration, by_gap = [], [], [], [], [], []
    for similar, label in ((False, "Any crudes"), (True, "Similar crudes (within 3 API)")):
        for noise in NOISE_CHECK:
            r = run(noise, similar)
            for rule in rules:
                sensitivity.append({
                    "slate": label, "offer_noise_usd_bbl": noise, "rule": rule,
                    "right_choice_pct": 100 * (1 - r["wrong|" + rule].mean()),
                    "mean_loss_usd_bbl": r["loss|" + rule].mean(),
                })
            if noise != OFFER_NOISE:
                continue

            for rule in rules:
                loss = r["loss|" + rule]
                # standard error by price scenario, since slates in one scenario share prices
                se = loss.groupby(r.scenario).mean().sem()
                summary.append({
                    "slate": label, "rule": rule,
                    "right_choice_pct": 100 * (1 - r["wrong|" + rule].mean()),
                    "mean_loss_usd_bbl": loss.mean(),
                    "mean_loss_95pct_range": 1.96 * se,
                    "mean_loss_usd_per_cargo": loss.mean() * CARGO_BBL,
                    "big_mistakes_pct_over_1usd": 100 * (loss > 1).mean(),
                })
            for name, text in (("ML prediction", "ML prediction as is"),
                               ("perfect_yields", "if yields were exact"),
                               ("perfect_sulfur", "if cut sulfur were exact")):
                by_property.append({
                    "slate": label, "case": text,
                    "right_choice_pct": 100 * (1 - r["wrong|" + name].mean()),
                    "mean_loss_usd_bbl": r["loss|" + name].mean(),
                })

            # triage: you can afford a lab assay for only some decisions. Which ones?
            base = r["loss|ML, averaged over its error bars"].to_numpy()
            orders = {
                "Pick by expected loss": np.argsort(-r.expected_loss.to_numpy(), kind="stable"),
                "Pick by low confidence": np.argsort(r.confidence.to_numpy(), kind="stable"),
                "Pick at random": np.random.default_rng(3).permutation(len(r)),
            }
            for how, order in orders.items():
                for share in range(0, 101, 5):
                    m = int(round(len(r) * share / 100))
                    remaining = base.sum() - base[order[:m]].sum()
                    triage.append({"slate": label, "method": how, "lab_assay_share_pct": share,
                                   "mean_loss_usd_bbl": remaining / len(r)})

            bins = pd.cut(r.confidence, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
            for b, g in r.groupby(bins, observed=True):
                calibration.append({
                    "slate": label, "stated_confidence_pct": 100 * g.confidence.mean(),
                    "actually_right_pct": 100 * (1 - g["wrong|ML, averaged over its error bars"].mean()),
                    "decisions": len(g)})

            gaps = pd.cut(r.gap, [0, 0.25, 0.5, 1, 1.5, 2, 3, np.inf], include_lowest=True,
                          labels=["0-0.25", "0.25-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "over 3"])
            for b, g in r.groupby(gaps, observed=True):
                by_gap.append({
                    "slate": label, "gap_between_best_two_usd_bbl": b,
                    "wrong_choice_pct": 100 * g["wrong|ML prediction"].mean(),
                    "decisions": len(g)})

    for rows, name in ((summary, "summary"), (sensitivity, "price_noise"), (by_property, "by_property"),
                       (triage, "triage"), (calibration, "confidence"), (by_gap, "by_gap")):
        save(pd.DataFrame(rows), name)

    pd.set_option("display.width", 200)
    for name, rows in (("summary", summary), ("by_property", by_property), ("confidence", calibration),
                       ("by_gap", by_gap), ("price_noise", sensitivity)):
        print(f"\n== {name}\n", pd.DataFrame(rows).round(3).to_string(index=False))
    t = pd.DataFrame(triage)
    print("\n== triage\n", t[t.lab_assay_share_pct.isin([0, 10, 20, 30, 50])].pivot_table(
        index=["slate", "method"], columns="lab_assay_share_pct", values="mean_loss_usd_bbl").round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
