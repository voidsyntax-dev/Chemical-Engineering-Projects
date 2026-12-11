"""Sanity checks.  Run:  python tests/test_project.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import common as C
import refinery as R
from build_table import recut, viscosity_at_40
from refinery import BASE_PRICES, CAPACITY, solve, value_per_tonne

#          naphtha kero diesel vgo residue | S: kero diesel vgo residue
SWEET = np.array([25, 15, 25, 25, 10, 0.02, 0.05, 0.2, 0.5], float)
SOUR = np.array([12, 10, 20, 30, 28, 0.4, 1.5, 3.0, 5.0], float)


def test_light_sweet_is_worth_more_than_heavy_sour():
    assert value_per_tonne(SWEET, BASE_PRICES) > value_per_tonne(SOUR, BASE_PRICES) + 20


def test_more_sulfur_never_raises_value():
    worse = SWEET.copy()
    worse[5:] *= 3
    assert value_per_tonne(worse, BASE_PRICES) <= value_per_tonne(SWEET, BASE_PRICES) + 1e-6


def test_extra_capacity_never_lowers_value():
    bigger = {k: 2 * v for k, v in CAPACITY.items()}
    assert value_per_tonne(SOUR, BASE_PRICES, bigger) >= value_per_tonne(SOUR, BASE_PRICES) - 1e-6


def test_extreme_crudes_still_solve():
    for assay in ([95, 3, 1, 1, 0, 0, 0, 0, 0], [0, 0, 5, 25, 70, 1, 2, 5, 9]):
        assert value_per_tonne(np.array(assay, float), BASE_PRICES) > 0


def test_gasoline_meets_octane():
    for assay in (SWEET, SOUR):
        f, _ = solve(assay, BASE_PRICES)
        parts = [(f["nap_gasoline"], R.RON["straight_run"]),
                 (R.REFORMATE_YIELD * f["nap_reformer"], R.RON["reformate"]),
                 (R.FCC_GASOLINE_YIELD * f["vgo_fcc"], R.RON["fcc_gasoline"])]
        total = sum(t for t, _ in parts)
        assert total > 0
        assert sum(t * ron for t, ron in parts) / total >= R.RON_MIN - 1e-6


def test_hydrogen_used_is_made_or_bought():
    for assay in (SWEET, SOUR):
        f, _ = solve(assay, BASE_PRICES)
        sk, sd = assay[5] / 100, assay[6] / 100
        used = (f["jet_treated"] * (R.HYDROTREAT_H2 + R.H2_PER_SULFUR * sk)
                + f["diesel_treated"] * (R.HYDROTREAT_H2 + R.H2_PER_SULFUR * sd)
                + f["vgo_hydrocracker"] * R.HYDROCRACKER_H2)
        assert used <= R.REFORMER_H2 * f["nap_reformer"] + f["h2_bought"] + 1e-6


def test_every_cut_goes_somewhere():
    f, _ = solve(SOUR, BASE_PRICES)
    for prefix, amount in (("nap_", SOUR[0]), ("vgo_", SOUR[3]), ("res_", SOUR[4])):
        assert abs(sum(v for k, v in f.items() if k.startswith(prefix)) - amount) < 1e-6


def test_removing_a_unit_never_raises_value():
    for unit in CAPACITY:
        without = value_per_tonne(SOUR, BASE_PRICES, {**CAPACITY, unit: 0.0})
        assert without <= value_per_tonne(SOUR, BASE_PRICES) + 1e-6


def test_recut_conserves_mass_and_sulfur():
    cuts = [(2, 0.57, 0.0), (20, 0.72, 0.01), (30, 0.82, 0.3), (30, 0.90, 1.2), (18, 1.0, 3.0)]
    five = recut(cuts, [20, 35, 55, 85])
    assert abs(sum(y for y, _, _ in five) - 100) < 1e-6
    before = sum(y * s for y, _, s in cuts)
    after = sum(y * s for y, _, s in five)
    assert abs(before - after) < 1e-6


def test_viscosity_interpolation_is_between_its_neighbours():
    v, how = viscosity_at_40([(20, 10.0), (50, 4.0)])
    assert how == "interpolated" and 4.0 < v < 10.0


def test_all_versions_of_a_crude_stay_together():
    groups = np.array(list("aabbbcddeeffgghh"))
    for train, test in C.group_folds(groups, 4, seed=0):
        assert not set(groups[train]) & set(groups[test])


def test_predicted_yields_total_100():
    import pandas as pd
    df = pd.DataFrame({"sulfur_wt": [1.0]})
    P = np.array([[30, 10, 20, 30, -2, 0, 0, 0, 0]], float)
    out = C.from_model_space(P, df)
    assert abs(out[0, :5].sum() - 100) < 1e-9 and (out[0, :5] >= 0).all()


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for name, f in tests:
        f()
        print("ok", name)
    print(f"{len(tests)} checks passed")
