"""Try to break the results.

1. Train on three publishers, test on the fourth (different labs and methods).
2. Drop one cheap test at a time: which ones earn their cost?
3. Train on fewer crudes: would more data help?
4. Change the refinery (no coker, bigger units): do the conclusions survive?

Usage:  python robustness.py [data folder]
Writes: results/robust_*.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
from decision import API_RANGE, OFFER_NOISE, SLATE_SIZE, make_slates, price_scenario
from models import MODELS
from refinery import CAPACITY, barrels_per_tonne, value_per_tonne

INPUTS = ["API gravity", "sulfur", "viscosity", "acidity (TAN)"]
REFINERIES = {
    "Base refinery": CAPACITY,
    "No coker": {**CAPACITY, "coker": 0.0},
    "Small sulfur plant": {**CAPACITY, "sulfur_plant": 0.45},
    "No hydrocracker": {**CAPACITY, "hydrocracker": 0.0},
    "Large upgrading units": {"hydrotreater": 45.0, "fcc": 36.0, "hydrocracker": 20.0, "reformer": 20.0,
                              "coker": 20.0, "sulfur_plant": 1.5},
}


def cv_error(model_name, X, Y, df, folds):
    truth = df[C.TARGETS].to_numpy(float)
    P = np.full_like(Y, np.nan)
    for train, test in folds:
        P[test] = MODELS[model_name]().fit(X[train], Y[train]).predict(X[test])
    err = np.nanmean(np.abs(C.from_model_space(P, df) - truth), axis=0)
    ny = len(C.YIELDS)
    return {"yield_error_wt_pct": err[:ny].mean(), "sulfur_error_wt_pct": err[ny:].mean()}


def publisher_holdout(df, X, Y):
    rows = []
    for source in sorted(df.source.unique()):
        test = np.where(df.source == source)[0]
        # also remove other publishers' versions of the tested crudes
        seen = set(df.group.iloc[test])
        strict = np.where((df.source != source) & ~df.group.isin(seen))[0]
        truth = df[C.TARGETS].to_numpy(float)[test]
        for name in ("API-gravity correlation", "Ensemble"):
            m = MODELS[name]().fit(X[strict], Y[strict])
            pred = C.from_model_space(m.predict(X[test]), df.iloc[test])
            err = np.nanmean(np.abs(pred - truth), axis=0)
            rows.append({"held_out_publisher": source, "model": name, "test_assays": len(test),
                         "training_assays": len(strict),
                         "yield_error_wt_pct": err[:5].mean(), "sulfur_error_wt_pct": err[5:].mean()})
    return pd.DataFrame(rows)


def input_importance(df, X, Y):
    rows = []
    cases = [("all four tests", [0, 1, 2, 3])]
    cases += [(f"without {name}", [c for c in range(4) if c != i]) for i, name in enumerate(INPUTS)]
    cases += [("API gravity and sulfur only", [0, 1])]
    for label, cols in cases:
        runs = [cv_error("Ensemble", X[:, cols], Y, df, C.group_folds(df.group.to_numpy(), 10, s))
                for s in range(2)]
        rows.append({"inputs": label, **pd.DataFrame(runs).mean().to_dict()})
    return pd.DataFrame(rows)


def learning_curve(df, X, Y):
    rows = []
    groups = df.group.to_numpy()
    rng = np.random.default_rng(0)
    for n_crudes in (20, 40, 60, 80, 100, None):
        runs, sizes = [], []
        for seed in range(2):
            folds = []
            for train, test in C.group_folds(groups, 10, seed):
                available = np.unique(groups[train])
                if n_crudes is not None:
                    available = rng.choice(available, n_crudes, replace=False)
                sub = train[np.isin(groups[train], available)]
                sizes.append(len(available))
                folds.append((sub, test))
            runs.append(cv_error("Ensemble", X, Y, df, folds))
        rows.append({"training_crudes": int(round(np.mean(sizes))), **pd.DataFrame(runs).mean().to_dict()})
    return pd.DataFrame(rows)


def solve(seed, sets, bbl, capacity):
    prices = price_scenario(np.random.default_rng(seed))
    return {name: np.array([value_per_tonne(a, prices, capacity) for a in A]) / bbl
            for name, A in sets.items()}


def quadratic_predictions(df):
    """Out-of-fold plain regression, on the same split as the ML predictions."""
    X, Y = C.features(df), C.to_model_space(df)
    P = np.empty_like(Y)
    for train, test in C.group_folds(df.group.to_numpy(), 10, seed=0):
        P[test] = MODELS["Quadratic regression"]().fit(X[train], Y[train]).predict(X[test])
    return C.from_model_space(P, df)


def old_assay_comparison(solved, design, api, groups):
    """Is ML as good as pulling an older lab assay of the same crude off the shelf?

    Uses only crudes that have two or more assays. One version is treated as the
    cargo's true quality, another as the library copy.
    """
    versions = {}
    for i, g in enumerate(groups):
        versions.setdefault(g, []).append(i)
    names = [g for g, v in versions.items() if len(v) > 1]
    rng = np.random.default_rng(21)
    losses = {"Another lab assay of the same crude": [], "ML prediction": [], "API-gravity correlation": []}
    for v in solved:
        market = design @ np.linalg.lstsq(design, v["true"], rcond=None)[0]
        for _ in range(50):
            picked = rng.choice(names, SLATE_SIZE, replace=False)
            pairs = [rng.choice(versions[g], 2, replace=False) for g in picked]
            now = np.array([p[0] for p in pairs])
            library = np.array([p[1] for p in pairs])
            price = market[now] + rng.normal(0, OFFER_NOISE, SLATE_SIZE)
            margin = v["true"][now] - price
            guesses = {"Another lab assay of the same crude": v["true"][library],
                       "ML prediction": v["ML prediction"][now],
                       "API-gravity correlation": v["API-gravity correlation"][now]}
            for name, guess in guesses.items():
                losses[name].append(margin.max() - margin[np.argmax(guess - price)])
    return pd.DataFrame([{"source_of_assay": name, "crudes": len(names), "mean_loss_usd_bbl": np.mean(l),
                          "right_choice_pct": 100 * np.mean(np.array(l) < 1e-9)}
                         for name, l in losses.items()])


def refinery_variants(data_dir, df):
    z = np.load(os.path.join(data_dir, "predictions.npz"))
    keep = np.where(df.api.between(*API_RANGE))[0]
    d = df.iloc[keep].reset_index(drop=True)
    sets = {"true": np.nan_to_num(d[C.TARGETS].to_numpy(float)), "ML prediction": z["pred"][keep],
            "Quadratic regression": quadratic_predictions(df)[keep],
            "Nearest neighbours": z["base_knn"][keep], "API-gravity correlation": z["base_api"][keep]}
    api, groups = d.api.to_numpy(), d.group.to_numpy()
    bbl = barrels_per_tonne(api)
    design = np.column_stack([np.ones(len(d)), api, d.sulfur_wt])
    rows = []
    for label, capacity in REFINERIES.items():
        solved = Parallel(n_jobs=max(1, (os.cpu_count() or 2) // 2))(
            delayed(solve)(5000 + s, sets, bbl, capacity) for s in range(80))
        for similar, slate_label in ((False, "Any crudes"), (True, "Similar crudes (within 3 API)")):
            rng = np.random.default_rng(11)
            losses = {name: [] for name in list(sets)[1:] + ["No prediction"]}
            for v in solved:
                market = design @ np.linalg.lstsq(design, v["true"], rcond=None)[0]
                for _ in range(50):
                    slate = make_slates(rng, api, groups, similar)
                    price = market[slate] + rng.normal(0, OFFER_NOISE, SLATE_SIZE)
                    margin = v["true"][slate] - price
                    for name in losses:
                        guess = market[slate] if name == "No prediction" else v[name][slate]
                        losses[name].append(margin.max() - margin[np.argmax(guess - price)])
            for name, loss in losses.items():
                rows.append({"refinery": label, "slate": slate_label, "rule": name,
                             "mean_loss_usd_bbl": np.mean(loss),
                             "right_choice_pct": 100 * np.mean(np.array(loss) < 1e-9)})
        if label == "Base refinery":
            shelf = old_assay_comparison(solved, design, api, groups)
            shelf.round(4).to_csv(os.path.join(C.RESULTS, "robust_old_assay.csv"), index=False)
            print(shelf.round(3).to_string(index=False))
        print("solved:", label, flush=True)
    return pd.DataFrame(rows)


def main(data_dir):
    df = C.load(data_dir)
    X, Y = C.features(df), C.to_model_space(df)
    os.makedirs(C.RESULTS, exist_ok=True)
    pd.set_option("display.width", 200)
    for name, make in (("publisher_holdout", lambda: publisher_holdout(df, X, Y)),
                       ("inputs", lambda: input_importance(df, X, Y)),
                       ("learning_curve", lambda: learning_curve(df, X, Y)),
                       ("refinery", lambda: refinery_variants(data_dir, df))):
        table = make()
        table.round(4).to_csv(os.path.join(C.RESULTS, f"robust_{name}.csv"), index=False)
        print(f"\n== {name}\n{table.round(3).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
