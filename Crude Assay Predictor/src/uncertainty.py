"""Error bars that mean what they say, and a check that they do.

Method: normalised split-conformal with cross-validation. For each test fold the
model is cross-validated again inside the training crudes only. Each of those
errors is divided by the Gaussian process's own uncertainty, and the 80th (or
90th) percentile of the result sets the width of the error bar. No test crude
influences its own error bar.

The same step stores, for every crude, a few hundred plausible versions of its
assay (prediction + a real past error, all nine properties taken together). The
decision analysis uses these.

Usage:  python uncertainty.py [data folder]
Writes: results/coverage.csv, <data folder>/predictions.npz
"""
import os
import sys

import numpy as np
import pandas as pd

import common as C
from models import MODELS, Ensemble

OUTER = 10
INNER = 8
LEVELS = [0.8, 0.9]
N_SAMPLES = 200
BASELINES = ["Average crude", "API-gravity correlation", "Nearest neighbours"]


def main(data_dir):
    df = C.load(data_dir)
    X, Y = C.features(df), C.to_model_space(df)
    truth = df[C.TARGETS].to_numpy(float)
    groups = df.group.to_numpy()
    n, k = Y.shape
    rng = np.random.default_rng(1)

    mean = np.empty((n, k))
    half = {lv: np.empty((n, k)) for lv in LEVELS}
    half_fixed = {lv: np.empty((n, k)) for lv in LEVELS}
    samples = np.empty((N_SAMPLES, n, k))
    base = {name: np.empty((n, k)) for name in BASELINES}

    for fold, (train, test) in enumerate(C.group_folds(groups, OUTER, seed=0)):
        # errors the model makes on training crudes it did not see
        resid = np.empty((len(train), k))
        sigma = np.empty((len(train), k))
        for a, b in C.group_folds(groups[train], INNER, seed=100 + fold):
            m = Ensemble().fit(X[train][a], Y[train][a])
            p, s = m.predict(X[train][b], return_std=True)
            resid[b] = Y[train][b] - p
            sigma[b] = s
        score = resid / sigma

        final = Ensemble().fit(X[train], Y[train])
        p, s = final.predict(X[test], return_std=True)
        mean[test] = p
        for lv in LEVELS:
            for j in range(k):
                ok = ~np.isnan(score[:, j])
                # finite-sample correction used by conformal prediction
                q = min(1.0, np.ceil((ok.sum() + 1) * lv) / ok.sum())
                half[lv][test, j] = np.quantile(np.abs(score[ok, j]), q) * s[:, j]
                half_fixed[lv][test, j] = np.quantile(np.abs(resid[ok, j]), q)

        complete = np.where(~np.isnan(score).any(axis=1))[0]
        for i, row in zip(test, range(len(test))):
            picks = rng.choice(complete, N_SAMPLES)
            samples[:, i, :] = p[row] + score[picks] * s[row]

        for name in BASELINES:
            base[name][test] = MODELS[name]().fit(X[train], Y[train]).predict(X[test])
        print(f"fold {fold + 1}/{OUTER}", flush=True)

    known = ~np.isnan(Y)
    rows = []
    for j, t in enumerate(C.TARGETS):
        m = known[:, j]
        row = {"property": C.LABELS[t]}
        for lv in LEVELS:
            err = np.abs(Y[m, j] - mean[m, j])
            pct = int(lv * 100)
            row[f"inside_{pct}pct_bar"] = 100 * np.mean(err <= half[lv][m, j])
            row[f"inside_{pct}pct_bar_fixed_width"] = 100 * np.mean(err <= half_fixed[lv][m, j])
        # width in wt% after converting both ends back
        lo = C.from_model_space_column(mean[:, j] - half[0.8][:, j], df, j)
        hi = C.from_model_space_column(mean[:, j] + half[0.8][:, j], df, j)
        row["median_80pct_halfwidth_wt"] = float(np.median((hi - lo)[m] / 2))
        rows.append(row)
    cov = pd.DataFrame(rows)
    os.makedirs(C.RESULTS, exist_ok=True)
    cov.round(3).to_csv(os.path.join(C.RESULTS, "coverage.csv"), index=False)
    print(cov.round(2).to_string(index=False))

    pred = C.from_model_space(mean, df)
    lo80 = np.column_stack([C.from_model_space_column(mean[:, j] - half[0.8][:, j], df, j) for j in range(k)])
    hi80 = np.column_stack([C.from_model_space_column(mean[:, j] + half[0.8][:, j], df, j) for j in range(k)])
    np.savez_compressed(
        os.path.join(data_dir, "predictions.npz"),
        pred=pred,
        lo80=lo80,
        hi80=hi80,
        samples=C.from_model_space(samples, df),
        base_average=C.from_model_space(base["Average crude"], df),
        base_api=C.from_model_space(base["API-gravity correlation"], df),
        base_knn=C.from_model_space(base["Nearest neighbours"], df),
    )
    err = np.nanmean(np.abs(pred - truth), axis=0)
    print("\nensemble mean absolute error:", dict(zip(C.TARGETS, err.round(3))))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
