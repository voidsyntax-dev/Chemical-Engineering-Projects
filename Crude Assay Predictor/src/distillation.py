"""An optional fifth test: simulated distillation (ASTM D7169).

A gas chromatography run that reports how much of the crude has boiled off by any
temperature. Here three readings are used: 150, 350 and 550 C.

No separate D7169 results are published with these assays, so each reading is
taken from the assay's own distillation yields with an assumed random error of
1 wt% added. Treat the gain as an estimate, probably on the optimistic side.

Usage:  python distillation.py [data folder]
Writes: results/distillation_errors.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import common as C
from models import Ensemble

TEMPS = (150, 350, 550)
CUTS_BELOW = {150: 1, 350: 3, 550: 4}   # how many of the five cuts boil off by then
READING_ERROR = 1.0                     # wt%, one standard deviation (assumed)


def readings(df, seed=5):
    """wt% of each crude boiling below each temperature, with lab error."""
    yields = df[C.YIELDS].to_numpy(float)
    exact = np.column_stack([yields[:, :CUTS_BELOW[t]].sum(axis=1) for t in TEMPS])
    return exact + np.random.default_rng(seed).normal(0, READING_ERROR, exact.shape)


def features(df, extra):
    return np.column_stack([C.features(df), extra])


def cross_validated(df):
    """Predictions from all five tests, each crude from a model that never saw it."""
    X, Y = features(df, readings(df)), C.to_model_space(df)
    P = np.empty_like(Y)
    for train, test in C.group_folds(df.group.to_numpy(), 10, seed=0):
        P[test] = Ensemble().fit(X[train], Y[train]).predict(X[test])
    return C.from_model_space(P, df)


def main(data_dir):
    df = C.load(data_dir)
    truth = df[C.TARGETS].to_numpy(float)
    four = np.load(os.path.join(data_dir, "predictions.npz"))["pred"]
    five = cross_validated(df)
    table = pd.DataFrame({
        "property": [C.LABELS[t] for t in C.TARGETS],
        "error_four_tests_wt": np.nanmean(np.abs(four - truth), axis=0),
        "error_with_distillation_wt": np.nanmean(np.abs(five - truth), axis=0),
    })
    os.makedirs(C.RESULTS, exist_ok=True)
    table.round(3).to_csv(os.path.join(C.RESULTS, "distillation_errors.csv"), index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
