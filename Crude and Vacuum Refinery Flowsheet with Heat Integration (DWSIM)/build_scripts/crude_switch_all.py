"""Run the preheat train on every published crude -> crude_switch_all_report.txt

For each crude the furnace and heater duty is worked out twice: from its full
assay, and from yields predicted using four lab tests by a model that never saw
that crude (10-fold split that keeps versions of a crude together).  As a
yardstick, a third estimate assumes it has the average yields of the training
crudes.

usage: python crude_switch_all.py [crude-assays data folder]
needs the packages of the Crude Assay Predictor project
"""
import os, sys

import numpy as np

import crude_switch as S

sys.path.insert(0, S.PREDICTOR_SRC)
import common as C
from models import Ensemble


def main():
    network, sections = S.load_network()
    base = S.design_crude_yields()
    df = C.load(S.DATA_DIR)
    X, Y = C.features(df), C.to_model_space(df)
    actual = df[C.YIELDS].to_numpy(float)
    predicted, average = np.empty_like(actual), np.empty_like(actual)
    for train, test in C.group_folds(df.group.to_numpy(), 10, seed=0):
        estimate = Ensemble().fit(X[train], Y[train]).predict(X[test])
        predicted[test] = C.from_model_space(estimate, df.iloc[test])[:, :5]
        average[test] = actual[train].mean(axis=0)

    def heater_mw(yields):
        out = []
        for row in yields:
            _, heater, _ = S.solve(network, sections, {c: v / base[c] for c, v in zip(S.CUTS, row)})
            out.append(sum(heater.values()) / 1000)
        return np.array(out)

    truth, guess, plain = heater_mw(actual), heater_mw(predicted), heater_mw(average)
    api = df.api.to_numpy()
    lines = ["PREHEAT TRAIN ON %d PUBLISHED ASSAYS (%d crudes)" % (len(df), df.group.nunique()), "",
             "Furnace and heater duty from the full assays: %.1f to %.1f MW, median %.1f MW (design crude 44.8 MW)"
             % (truth.min(), truth.max(), np.median(truth)), "",
             "%-34s %8s %12s %12s %12s" % ("Error against the full assay", "crudes", "typical MW", "9 in 10 MW", "worst MW")]
    for label, mask in (("All", np.full(len(df), True)), ("API under 25 (heavy)", api < 25),
                        ("API 25 to 35 (medium)", (api >= 25) & (api <= 35)), ("API over 35 (light)", api > 35)):
        for method, values in (("four lab tests", guess), ("assume an average crude", plain)):
            error = np.abs(values - truth)[mask]
            lines.append("%-34s %8d %12.1f %12.1f %12.1f" % (
                "%s: %s" % (label.split(" (")[0], method), mask.sum(), np.median(error), np.quantile(error, 0.9), error.max()))
        lines.append("")
    lines.append("typical = median error.  9 in 10 = nine crudes out of ten have an error no larger than this.")
    lines.append("Same simplifications as crude_switch.py; very light crudes are far from the design case.")
    open(os.path.join(S.ROOT, "crude_switch_all_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
