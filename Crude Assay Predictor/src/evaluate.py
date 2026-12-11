"""Compare predictors on crudes they have never seen.

10-fold cross-validation grouped by crude, repeated with 5 different splits.

Usage:  python evaluate.py [data folder]
Writes: results/model_comparison.csv, results/model_errors_by_property.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import common as C
from models import MODELS

REPEATS = 5
FOLDS = 10


def out_of_fold(make, X, Y, df, groups, seed):
    P = np.empty_like(Y)
    for train, test in C.group_folds(groups, FOLDS, seed):
        model = make().fit(X[train], Y[train])
        P[test] = model.predict(X[test])
    return C.from_model_space(P, df)


def main(data_dir):
    df = C.load(data_dir)
    X, Y = C.features(df), C.to_model_space(df)
    truth = df[C.TARGETS].to_numpy(float)
    groups = df.group.to_numpy()
    print(f"{len(df)} assays, {df.group.nunique()} different crudes")

    errors = {}
    for name, make in MODELS.items():
        runs = [np.nanmean(np.abs(out_of_fold(make, X, Y, df, groups, seed) - truth), axis=0)
                for seed in range(REPEATS)]
        errors[name] = np.mean(runs, axis=0)
        print("done:", name, flush=True)

    table = pd.DataFrame(errors, index=[C.LABELS[t] for t in C.TARGETS]).T
    # skill: share of the "average crude" error that a model removes
    skill = 1 - table / table.loc["Average crude"]
    summary = pd.DataFrame({
        "yield_error_wt_pct": table.iloc[:, :len(C.YIELDS)].mean(axis=1),
        "sulfur_error_wt_pct": table.iloc[:, len(C.YIELDS):].mean(axis=1),
        "skill_pct": 100 * skill.mean(axis=1),
    }).sort_values("skill_pct", ascending=False)

    os.makedirs(C.RESULTS, exist_ok=True)
    table.round(4).to_csv(os.path.join(C.RESULTS, "model_errors_by_property.csv"), index_label="model")
    summary.round(4).to_csv(os.path.join(C.RESULTS, "model_comparison.csv"), index_label="model")
    print("\n", summary.round(3).to_string())
    print("\nmean absolute error by property (wt%):\n", table.T.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
