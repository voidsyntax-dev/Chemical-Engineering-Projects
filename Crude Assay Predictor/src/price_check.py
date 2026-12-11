"""Do the results depend on the prices used?

The main study uses 2025 market prices (see refinery.py). This repeats the
buying simulation with a different, round set of assumed prices.

Usage:  python price_check.py [data folder]      (run uncertainty.py first)
Writes: results/price_values.csv, results/price_check.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import common as C
from buying import buy
from refinery import BASE_PRICES, EIA_2025, ILLUSTRATIVE_PRICES, barrels_per_tonne, value_per_tonne

BRENT_2025 = 69.14                # $/bbl, same EIA table


def main(data_dir):
    table = pd.DataFrame({"product": list(BASE_PRICES),
                          "2025_usd_t": list(BASE_PRICES.values()),
                          "source": ["EIA 2025" if k in EIA_2025 else "scaled with diesel" for k in BASE_PRICES],
                          "illustrative_usd_t": [ILLUSTRATIVE_PRICES[k] for k in BASE_PRICES]})
    os.makedirs(C.RESULTS, exist_ok=True)
    table.round(1).to_csv(os.path.join(C.RESULTS, "price_values.csv"), index=False)
    print(table.round(1).to_string(index=False))

    df = C.load(data_dir)
    z = np.load(os.path.join(data_dir, "predictions.npz"))
    sets = {"API-gravity correlation": z["base_api"], "Nearest neighbours": z["base_knn"], "ML ensemble": z["pred"]}
    rows = []
    for label, prices in (("2025 prices", BASE_PRICES), ("Illustrative prices", ILLUSTRATIVE_PRICES)):
        rows.append(buy(df, sets, prices).assign(prices=label))
    decision = pd.concat(rows)
    decision.round(3).to_csv(os.path.join(C.RESULTS, "price_check.csv"), index=False)
    print("\n" + decision.round(3).to_string(index=False))

    d = df[df.api.between(30, 40) & (df.sulfur_wt < 0.5)]
    worth = [value_per_tonne(np.nan_to_num(a), BASE_PRICES) / barrels_per_tonne(api)
             for a, api in zip(d[C.TARGETS].to_numpy(float), d.api)]
    print(f"\nLight sweet crudes are worth ${np.median(worth):.2f}/bbl to the model refinery; "
          f"Brent averaged ${BRENT_2025} in 2025")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.DEFAULT_DATA)
