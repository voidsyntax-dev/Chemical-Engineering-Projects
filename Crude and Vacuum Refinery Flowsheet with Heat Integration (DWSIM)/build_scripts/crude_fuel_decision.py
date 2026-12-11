"""Does furnace fuel change which crude a refinery should buy?  -> crude_fuel_decision_report.txt

Repeats the buying simulation of the crude assay project (a buyer picks the best
of five offered crudes) and subtracts each crude's preheat furnace fuel, from
crude_switch.py, from what it is worth.  The buyer only has the four-test
prediction; the right answer uses the full assay.

usage: python crude_fuel_decision.py [crude-assays data folder]
needs the predictor's packages, and predictions.npz from its evaluate.py
"""
import os, sys

import numpy as np

import crude_switch as S

sys.path.insert(0, S.PREDICTOR_SRC)
import common as C
from decision import API_RANGE, OFFER_NOISE, SLATE_SIZE, make_slates, price_scenario, values
from refinery import barrels_per_tonne

N_SCENARIOS, SLATES = 60, 100
FUEL_PRICES = (5.0, 10.0)               # US$ per GJ
CRUDE_T_PER_H = 589.0


def fuel_cost_per_barrel(yields, bbl_per_tonne, price_per_gj):
    """Furnace and heater fuel to preheat one barrel of each crude, US$."""
    network, sections = S.load_network()
    base = S.design_crude_yields()
    megawatts = np.array([
        sum(S.solve(network, sections, {c: v / base[c] for c, v in zip(S.CUTS, row)})[1].values()) / 1000
        for row in yields])
    gj_per_tonne = megawatts / S.FURNACE_EFF * 3.6 / CRUDE_T_PER_H
    return gj_per_tonne * price_per_gj / bbl_per_tonne, megawatts


def main():
    df = C.load(S.DATA_DIR)
    saved = np.load(os.path.join(S.DATA_DIR, "predictions.npz"))
    assert len(saved["pred"]) == len(df), "predictions.npz is out of date: rerun evaluate.py"
    keep = np.where(df.api.between(*API_RANGE))[0]
    d = df.iloc[keep]
    true = np.nan_to_num(d[C.TARGETS].to_numpy(float))
    pred = saved["pred"][keep]
    api, sulfur, groups = d.api.to_numpy(), d.sulfur_wt.to_numpy(), d.group.to_numpy()
    bbl = barrels_per_tonne(api)

    fuel = {}
    for price in FUEL_PRICES:
        fuel[price] = (fuel_cost_per_barrel(true[:, :5], bbl, price)[0],
                       fuel_cost_per_barrel(pred[:, :5], bbl, price)[0])
    true_fuel, pred_fuel = fuel[FUEL_PRICES[0]]
    error = np.abs(pred_fuel - true_fuel)

    scenarios = []
    for s in range(N_SCENARIOS):
        prices = price_scenario(np.random.default_rng(1000 + s))
        scenarios.append((values(true, prices, bbl), values(pred, prices, bbl)))
        print("price scenario %d of %d" % (s + 1, N_SCENARIOS), end="\r", flush=True)

    lines = ["DOES FURNACE FUEL CHANGE WHICH CRUDE TO BUY?",
             "%d assays with API %d-%d, %d decisions between five crudes" % (len(d), *API_RANGE, N_SCENARIOS * SLATES), "",
             "Furnace fuel at $%g/GJ: %.2f to %.2f $/bbl across the crudes (middle half: %.2f to %.2f)"
             % (FUEL_PRICES[0], true_fuel.min(), true_fuel.max(), *np.quantile(true_fuel, [0.25, 0.75])),
             "Error in that cost from using four lab tests: typical %.3f $/bbl, 9 in 10 within %.3f"
             % (np.median(error), np.quantile(error, 0.9))]
    design = np.column_stack([np.ones(len(d)), api, sulfur])
    for price in FUEL_PRICES:
        true_fuel, pred_fuel = fuel[price]
        rng = np.random.default_rng(7)
        rows = []
        for v_true, v_pred in scenarios:
            market = design @ np.linalg.lstsq(design, v_true, rcond=None)[0]
            for _ in range(SLATES):
                k = make_slates(rng, api, groups, False)
                offer = market[k] + rng.normal(0, OFFER_NOISE, SLATE_SIZE)
                margin = v_true[k] - true_fuel[k] - offer                  # what is really earned
                best, best_no_fuel = np.argmax(margin), np.argmax(v_true[k] - offer)
                ignore = np.argmax(v_pred[k] - offer)
                include = np.argmax(v_pred[k] - pred_fuel[k] - offer)
                exact_fuel = np.argmax(v_pred[k] - true_fuel[k] - offer)
                rows.append((best != best_no_fuel, ignore != include, include != exact_fuel,
                             ignore == best, include == best,
                             margin[best] - margin[ignore], margin[best] - margin[include]))
        r = np.array(rows, float).mean(axis=0)
        lines += ["", "Fuel at $%g/GJ" % price,
                  "  Fuel changes which crude is truly best:            %5.1f %% of decisions" % (100 * r[0]),
                  "  Fuel changes what the four-test buyer picks:       %5.1f %%" % (100 * r[1]),
                  "  Error in the predicted fuel cost changes the pick: %5.1f %%" % (100 * r[2]),
                  "  Buyer ignoring fuel:   right %5.1f %%, loses $%.3f/bbl" % (100 * r[3], r[5]),
                  "  Buyer including fuel:  right %5.1f %%, loses $%.3f/bbl" % (100 * r[4], r[6])]
    lines += ["", "Fuel comes from the simplified preheat-train model (crude_switch.py); it is rough for very light crudes."]
    open(os.path.join(S.ROOT, "crude_fuel_decision_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
