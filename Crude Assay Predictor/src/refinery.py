"""A small linear-programming model of a refinery: what is one crude worth?

Given the five cut yields and cut sulfurs of a crude, the model decides where to
send every stream to earn the most, within unit capacities and product sulfur
limits.

    naphtha  -> sold, blended straight into gasoline, or upgraded in the reformer
    kerosene -> jet (directly if already below 0.3% S, otherwise hydrotreated), fuel oil, or sold off
    diesel   -> hydrotreated to 10 ppm diesel, sold as high-sulfur gasoil, or fuel oil
    VGO      -> catalytic cracker (FCC), hydrocracker, fuel oil, or sold off cheaply
    residue  -> coker, fuel oil, or dumped as low-value high-sulfur residue

Gasoline is a blend of straight-run naphtha, reformate and FCC gasoline, and must
reach 91 octane (RON). Fuel oil is blended in two grades, 0.5% S and 3.5% S
maximum. Hydrogen made by the reformer feeds the hydrotreater and hydrocracker;
any shortfall is bought.

Unit yields, octane numbers and hydrogen use are rounded textbook-style
assumptions, the same for every crude. In a real refinery they vary with the
feed (a naphthenic naphtha reforms better than a paraffinic one).

Product prices are 2025 market averages where published (see below). Costs and
capacities are round illustrative figures, not data from any real refinery.
"""
import numpy as np
from scipy.optimize import linprog

# Round assumed prices, $ per tonne. They set the ratios for products that have
# no published figure below, and price_check.py reruns the study with them.
ILLUSTRATIVE_PRICES = {
    "lpg": 520, "naphtha": 600, "gasoline": 760, "jet": 790, "diesel": 780,
    "gasoil_hs": 690, "fo_low_s": 540, "fo_high_s": 420, "dump": 280, "coke": 80,
}

# 2025 annual average spot prices, US Energy Information Administration,
# https://www.eia.gov/dnav/pet/pet_pri_spt_s1_a.htm
# product: ($/gal, typical density in t/m3)
EIA_2025 = {
    "gasoline": (2.017, 0.745),   # US Gulf Coast conventional regular
    "jet": (2.114, 0.800),        # US Gulf Coast kerosene-type jet fuel
    "diesel": (2.222, 0.840),     # US Gulf Coast ultra-low-sulfur No. 2
    "lpg": (0.750, 0.508),        # propane, Mont Belvieu
}
GALLONS_PER_M3 = 264.172


def _prices_2025():
    """$ per tonne. Products without a published figure keep their ratio to diesel."""
    real = {k: gal * GALLONS_PER_M3 / density for k, (gal, density) in EIA_2025.items()}
    scale = real["diesel"] / ILLUSTRATIVE_PRICES["diesel"]
    return {k: real.get(k, v * scale) for k, v in ILLUSTRATIVE_PRICES.items()}


BASE_PRICES = _prices_2025()

# tonnes per 100 tonnes of crude
CAPACITY = {"hydrotreater": 30.0, "fcc": 24.0, "hydrocracker": 10.0, "reformer": 14.0,
            "coker": 10.0, "sulfur_plant": 0.75}

COST_HYDROTREAT = 18.0     # $/t feed
COST_FCC = 40.0            # $/t feed
COST_HYDROCRACK = 35.0     # $/t feed, hydrogen not included
COST_REFORM = 30.0         # $/t feed
COST_COKER = 55.0          # $/t feed
COST_SULFUR = 150.0        # $/t sulfur recovered, hydrogen not included
COST_HYDROGEN = 2000.0     # $/t hydrogen bought

# gasoline blending, research octane number
RON = {"straight_run": 65.0, "reformate": 98.0, "fcc_gasoline": 92.0}
RON_MIN = 91.0
REFORMATE_YIELD, REFORMER_LPG, REFORMER_H2 = 0.83, 0.08, 0.025
FCC_GASOLINE_YIELD = 0.50
HYDROCRACKER_H2 = 0.025          # t per t of VGO
# hydrotreating uses a little hydrogen on the oil plus more per tonne of sulfur removed
HYDROTREAT_H2, H2_PER_SULFUR = 0.004, 0.2

VARS = ["nap_sell", "nap_gasoline", "nap_reformer",
        "jet_direct", "jet_treated", "kero_fol", "kero_foh", "kero_dump",
        "diesel_treated", "diesel_hs", "diesel_fol", "diesel_foh",
        "vgo_fcc", "vgo_hydrocracker", "vgo_fol", "vgo_foh", "vgo_dump",
        "res_coker", "res_fol", "res_foh", "res_dump",
        "h2_bought"]
IX = {v: i for i, v in enumerate(VARS)}


def solve(assay, p, capacity=CAPACITY):
    """assay: 5 yields (wt%) then sulfur of kero, diesel, VGO, residue (wt%).

    Returns (flows, value): the tonnes sent each way per 100 t of crude, and the
    revenue minus processing cost in $ per tonne of crude.
    """
    capacity = {**CAPACITY, **capacity}
    naphtha, kero, diesel, vgo, residue = assay[:5]
    sk, sd, sv, sr = (s / 100 for s in assay[5:9])

    gain = np.zeros(len(VARS))
    gain[IX["nap_sell"]] = p["naphtha"]
    gain[IX["nap_gasoline"]] = p["gasoline"]
    gain[IX["nap_reformer"]] = REFORMATE_YIELD * p["gasoline"] + REFORMER_LPG * p["lpg"] - COST_REFORM
    gain[IX["h2_bought"]] = -COST_HYDROGEN
    gain[IX["jet_direct"]] = p["jet"]
    gain[IX["jet_treated"]] = p["jet"] - COST_HYDROTREAT - COST_SULFUR * sk
    gain[IX["diesel_treated"]] = p["diesel"] - COST_HYDROTREAT - COST_SULFUR * sd
    gain[IX["diesel_hs"]] = p["gasoil_hs"] - 500 * sd   # discount grows with sulfur
    # FCC: gasoline, diesel-range oil, LPG; the rest is coke and gas burnt as fuel
    fcc = FCC_GASOLINE_YIELD * p["gasoline"] + 0.20 * p["gasoil_hs"] + 0.17 * p["lpg"]
    gain[IX["vgo_fcc"]] = fcc - COST_FCC - COST_SULFUR * 0.7 * sv
    # hydrocracker: clean diesel and jet, removes nearly all the sulfur
    hydrocrack = 0.48 * p["diesel"] + 0.28 * p["jet"] + 0.18 * p["naphtha"] + 0.06 * p["lpg"]
    gain[IX["vgo_hydrocracker"]] = hydrocrack - COST_HYDROCRACK - COST_SULFUR * 0.99 * sv
    coker = 0.07 * p["lpg"] + 0.14 * p["naphtha"] + 0.48 * p["gasoil_hs"] + 0.27 * p["coke"]
    gain[IX["res_coker"]] = coker - COST_COKER - COST_SULFUR * 0.35 * sr
    for v in VARS:
        if v.endswith("_fol"):
            gain[IX[v]] = p["fo_low_s"]
        elif v.endswith("_foh"):
            gain[IX[v]] = p["fo_high_s"]
    # sour streams that fit nowhere else can always be sold off cheaply
    gain[IX["res_dump"]] = p["dump"]
    gain[IX["vgo_dump"]] = p["dump"]
    gain[IX["kero_dump"]] = p["dump"]

    # every tonne of each cut goes somewhere
    A_eq = np.zeros((5, len(VARS)))
    for row, prefix in enumerate([("nap_",), ("jet_", "kero_"), ("diesel_",), ("vgo_",), ("res_",)]):
        for v in VARS:
            if v.startswith(prefix):
                A_eq[row, IX[v]] = 1
    b_eq = [naphtha, kero, diesel, vgo, residue]

    A, b = [], []

    def limit(coeffs, bound):
        row = np.zeros(len(VARS))
        for v, c in coeffs.items():
            row[IX[v]] = c
        A.append(row)
        b.append(bound)

    limit({"jet_treated": 1, "diesel_treated": 1}, capacity["hydrotreater"])
    limit({"vgo_fcc": 1}, capacity["fcc"])
    limit({"vgo_hydrocracker": 1}, capacity["hydrocracker"])
    limit({"nap_reformer": 1}, capacity["reformer"])
    limit({"res_coker": 1}, capacity["coker"])
    limit({"jet_treated": sk, "diesel_treated": sd, "vgo_fcc": 0.7 * sv,
           "vgo_hydrocracker": 0.99 * sv, "res_coker": 0.35 * sr},
          capacity["sulfur_plant"])
    # octane: blend by mass, written as sum(tonnes * (minimum - octane)) <= 0
    limit({"nap_gasoline": RON_MIN - RON["straight_run"],
           "nap_reformer": REFORMATE_YIELD * (RON_MIN - RON["reformate"]),
           "vgo_fcc": FCC_GASOLINE_YIELD * (RON_MIN - RON["fcc_gasoline"])}, 0.0)
    # hydrogen: used - made by the reformer - bought <= 0 (any surplus is burnt)
    limit({"jet_treated": HYDROTREAT_H2 + H2_PER_SULFUR * sk,
           "diesel_treated": HYDROTREAT_H2 + H2_PER_SULFUR * sd,
           "vgo_hydrocracker": HYDROCRACKER_H2,
           "nap_reformer": -REFORMER_H2,
           "h2_bought": -1}, 0.0)
    # blend sulfur limits, written as sum(x * (sulfur - limit)) <= 0
    for suffix, spec in (("_fol", 0.005), ("_foh", 0.035)):
        limit({"kero" + suffix: sk - spec, "diesel" + suffix: sd - spec,
               "vgo" + suffix: sv - spec, "res" + suffix: sr - spec}, 0.0)

    bounds = [(0, None)] * len(VARS)
    if sk > 0.003:
        bounds[IX["jet_direct"]] = (0, 0)

    sol = linprog(-gain, A_ub=A, b_ub=b, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    return dict(zip(VARS, sol.x)), -sol.fun / 100


def value_per_tonne(assay, p, capacity=CAPACITY):
    """What the crude is worth to the refinery, in $ per tonne."""
    return solve(assay, p, capacity)[1]


def barrels_per_tonne(api):
    sg = 141.5 / (api + 131.5)
    return 6.2898 / (sg * 0.999016)
