"""Estimate a full assay from four cheap lab tests.

Example:
    python predict.py --api 31.5 --sulfur 1.8 --visc40 9.5 --tan 0.15

Optionally add simulated distillation results (wt% boiled off by 150, 350 and
550 C) for a much tighter estimate:
    python predict.py --api 31.5 --sulfur 1.8 --visc40 9.5 --tan 0.15 --d150 15 --d350 48 --d550 78

Prints cut yields and cut sulfur with 80% error bars, and what the crude would
be worth to the model refinery. The error bars cover both the model's error and
the between-laboratory scatter of the four tests (see labtests.py).
"""
import argparse

import numpy as np
import pandas as pd

import common as C
import distillation
import labtests
from models import Ensemble
from refinery import BASE_PRICES, barrels_per_tonne, value_per_tonne

LEVEL = 0.8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", type=float, required=True, help="API gravity")
    ap.add_argument("--sulfur", type=float, required=True, help="total sulfur, wt%%")
    ap.add_argument("--visc40", type=float, required=True, help="viscosity at 40 C, cSt")
    ap.add_argument("--tan", type=float, required=True, help="total acid number, mg KOH/g")
    for t in distillation.TEMPS:
        ap.add_argument(f"--d{t}", type=float, help=f"optional: wt%% boiled off by {t} C")
    ap.add_argument("--data", default=C.DEFAULT_DATA, help="folder holding combined.csv")
    a = ap.parse_args()
    if not (a.api > 0 and a.sulfur >= 0 and a.visc40 > 0 and a.tan >= 0):
        ap.error("measurements must be positive")
    boiled = [getattr(a, f"d{t}") for t in distillation.TEMPS]
    use_distillation = any(b is not None for b in boiled)
    if use_distillation and (None in boiled or not 0 <= boiled[0] <= boiled[1] <= boiled[2] <= 100):
        ap.error("give all of --d150 --d350 --d550, rising, between 0 and 100")

    df = C.load(a.data)
    X, Y = C.features(df), C.to_model_space(df)
    if use_distillation:
        X = distillation.features(df, distillation.readings(df))

    def inputs(table):
        """Model inputs for rows of new measurements."""
        if not use_distillation:
            return C.features(table)
        return distillation.features(table, np.tile(boiled, (len(table), 1)))
    groups = df.group.to_numpy()

    # error-bar width: errors on crudes the model did not see, relative to how unsure it was
    resid, sigma = np.empty_like(Y), np.empty_like(Y)
    for train, test in C.group_folds(groups, 10, seed=0):
        p, s = Ensemble().fit(X[train], Y[train]).predict(X[test], return_std=True)
        resid[test], sigma[test] = Y[test] - p, s
    q = np.nanquantile(np.abs(resid / sigma), LEVEL, axis=0)

    new = pd.DataFrame({"api": [a.api], "sulfur_wt": [a.sulfur], "visc40_cst": [a.visc40],
                        "tan_mgkoh_g": [a.tan]})
    model = Ensemble().fit(X, Y)
    mean, std = model.predict(inputs(new), return_std=True)
    pred = C.from_model_space(mean, new)[0]

    # how far the prediction moves if another lab had run the four tests
    repeats = labtests.remeasure(pd.concat([new] * 200, ignore_index=True), np.random.default_rng(0))
    spread = C.from_model_space(model.predict(inputs(repeats)), repeats).std(axis=0)

    outside = [name for name in ("api", "sulfur_wt", "visc40_cst", "tan_mgkoh_g")
               if not df[name].min() <= new[name][0] <= df[name].max()]
    if outside:
        print("Warning: outside the range of the training crudes:", ", ".join(outside))

    print(f"\n{'':18s}{'estimate':>10s}   80% range  (wt%)")
    for j, name in enumerate(C.TARGETS):
        lo = C.from_model_space_column(mean[:, j] - q[j] * std[:, j], new, j)[0]
        hi = C.from_model_space_column(mean[:, j] + q[j] * std[:, j], new, j)[0]
        # 1.2816 standard deviations either side holds 80%; errors add in quadrature
        lo = max(0.0, pred[j] - np.hypot(pred[j] - lo, 1.2816 * spread[j]))
        hi = pred[j] + np.hypot(hi - pred[j], 1.2816 * spread[j])
        digits = 1 if name in C.YIELDS else 3
        print(f"{C.LABELS[name]:18s}{pred[j]:10.{digits}f}   {lo:.{digits}f} to {hi:.{digits}f}")
    worth = value_per_tonne(pred, BASE_PRICES) / barrels_per_tonne(a.api)
    print(f"\nWorth to the model refinery at base prices: ${worth:.2f} per barrel")


if __name__ == "__main__":
    main()
