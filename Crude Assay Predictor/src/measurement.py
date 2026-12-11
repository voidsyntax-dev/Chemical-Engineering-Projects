"""Does lab error in the four quick tests matter?

Each test crude is "re-measured" many times with the between-laboratory scatter
in labtests.py, and the model (which never saw that crude) predicts from each
noisy set. Three questions:

  1. How far does the prediction move?
  2. Do the 80% error bars still hold, and do they hold better if widened to
     include lab error?
  3. Does it change which crude gets bought?

Usage:  python measurement.py [data folder]      (run uncertainty.py first)
Writes: results/lab_error_properties.csv, results/lab_error_decision.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import common as C
import labtests
from buying import buy
from models import Ensemble

N_REPEATS = 100
N_DECISION_REPEATS = 5
Z80 = 1.2816


def main(data_dir):
    df = C.load(data_dir)
    z = np.load(os.path.join(data_dir, "predictions.npz"))
    X, Y = C.features(df), C.to_model_space(df)
    groups = df.group.to_numpy()
    n, k = Y.shape
    rng = np.random.default_rng(11)
    noisy = [labtests.remeasure(df, rng) for _ in range(N_REPEATS)]
    noisy_X = [C.features(d) for d in noisy]
    P = np.empty((N_REPEATS, n, k))

    # same folds as uncertainty.py, so the error bars belong to these models
    for fold, (train, test) in enumerate(C.group_folds(groups, 10, seed=0)):
        model = Ensemble().fit(X[train], Y[train])
        for r in range(N_REPEATS):
            P[r, test] = model.predict(noisy_X[r][test])
        print(f"fold {fold + 1}/10", flush=True)
    # a noisy sulfur reading also shifts the cut sulfurs, which are ratios to it
    P = np.stack([C.from_model_space(P[r], noisy[r]) for r in range(N_REPEATS)])

    truth = df[C.TARGETS].to_numpy(float)
    clean, lo, hi = z["pred"], z["lo80"], z["hi80"]
    spread = P.std(axis=0)
    # widen each side of the bar by the lab-error spread, added in quadrature
    wide_lo = clean - np.hypot(clean - lo, Z80 * spread)
    wide_hi = clean + np.hypot(hi - clean, Z80 * spread)
    shift = P - clean            # how far lab error moves the prediction

    rows = []
    for j, t in enumerate(C.TARGETS):
        m = ~np.isnan(truth[:, j])
        moved = truth[None, m, j] - shift[:, m, j]   # same as moving the bar by the shift
        rows.append({
            "property": C.LABELS[t],
            "model_error_wt": np.mean(np.abs(clean[m, j] - truth[m, j])),
            "model_error_with_lab_noise_wt": np.mean(np.abs(P[:, m, j] - truth[m, j])),
            "typical_shift_from_lab_noise_wt": np.mean(np.abs(shift[:, m, j])),
            "inside_80pct_bar_clean_inputs": 100 * np.mean((truth[m, j] >= lo[m, j]) & (truth[m, j] <= hi[m, j])),
            "inside_80pct_bar_noisy_inputs": 100 * np.mean((moved >= lo[m, j]) & (moved <= hi[m, j])),
            "inside_widened_bar_noisy_inputs": 100 * np.mean((moved >= wide_lo[m, j]) & (moved <= wide_hi[m, j])),
        })
    props = pd.DataFrame(rows)
    os.makedirs(C.RESULTS, exist_ok=True)
    props.round(3).to_csv(os.path.join(C.RESULTS, "lab_error_properties.csv"), index=False)
    pd.set_option("display.width", 200)
    print(props.round(3).T.to_string())

    sets = {"Model, exact test results": clean}
    for r in range(N_DECISION_REPEATS):
        sets[f"noisy{r}"] = P[r]
    table = buy(df, sets)
    noisy_rows = table[table.method.str.startswith("noisy")]
    decision = pd.concat([
        table[~table.method.str.startswith("noisy")],
        pd.DataFrame([{"method": "Model, test results with lab error",
                       "right_choice_pct": noisy_rows.right_choice_pct.mean(),
                       "mean_loss_usd_bbl": noisy_rows.mean_loss_usd_bbl.mean()}]),
    ])
    decision.round(3).to_csv(os.path.join(C.RESULTS, "lab_error_decision.csv"), index=False)
    print(decision.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
