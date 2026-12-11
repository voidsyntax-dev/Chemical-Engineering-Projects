"""A shorter version of the buying simulation in decision.py, for side checks."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import common as C
from decision import API_RANGE, OFFER_NOISE, SLATE_SIZE, make_slates, price_scenario, values
from refinery import BASE_PRICES, barrels_per_tonne

N_SCENARIOS = 60
SLATES = 100


def _solve(seed, sets, bbl, base):
    prices = price_scenario(np.random.default_rng(seed), base)
    return {name: values(a, prices, bbl) for name, a in sets.items()}


def buy(df, predictions, base=BASE_PRICES):
    """How often each set of predicted assays picks the best of five crudes.

    predictions: name -> array (all crudes, 9 properties).
    """
    keep = np.where(df.api.between(*API_RANGE))[0]
    d = df.iloc[keep]
    api, sulfur, groups = d.api.to_numpy(), d.sulfur_wt.to_numpy(), d.group.to_numpy()
    sets = {"true": np.nan_to_num(d[C.TARGETS].to_numpy(float))}
    sets.update({name: a[keep] for name, a in predictions.items()})
    bbl = barrels_per_tonne(api)
    solved = Parallel(n_jobs=-2)(delayed(_solve)(1000 + s, sets, bbl, base) for s in range(N_SCENARIOS))

    design = np.column_stack([np.ones(len(d)), api, sulfur])
    rng = np.random.default_rng(7)
    right = {name: [] for name in predictions}
    loss = {name: [] for name in predictions}
    for v in solved:
        market = design @ np.linalg.lstsq(design, v["true"], rcond=None)[0]
        for _ in range(SLATES):
            slate = make_slates(rng, api, groups, False)
            price = market[slate] + rng.normal(0, OFFER_NOISE, SLATE_SIZE)
            margin = v["true"][slate] - price
            for name in predictions:
                pick = np.argmax(v[name][slate] - price)
                right[name].append(pick == np.argmax(margin))
                loss[name].append(margin.max() - margin[pick])
    return pd.DataFrame([{"method": name,
                          "right_choice_pct": 100 * np.mean(right[name]),
                          "mean_loss_usd_bbl": np.mean(loss[name])} for name in predictions])
