"""How does the preheat train cope with a different crude?  -> crude_switch_report.txt

The exchangers stay as they are (same UA).  A new crude changes how much of
each cut there is, so every hot stream's flow is scaled by
(new yield / yield of the design crude), and the network temperatures and the
remaining furnace duty are solved again.

Yields come from published assays and, if the packages of the Crude Assay
Predictor project are installed, also from its estimate using four lab tests
(trained without that crude).

usage: python crude_switch.py [crude-assays data folder]
The data folder (see the predictor's README) defaults to crude-assays in the
repository root.
"""
import csv, json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import assay
from rate_preheat_train import stream_data

REPO = os.path.dirname(ROOT)
PREDICTOR_SRC = os.path.join(REPO, "Crude Assay Predictor", "src")
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "crude-assays")
CRUDES = [("Lighter: Upper Zakum", "UPPER-ZAKHUM"), ("Heavier: Basrah Heavy", "basrah-heavy")]
CUTS = ["naphtha", "kero", "diesel", "vgo", "residue"]
# which cut each hot stream of the network carries
CUT_OF = {"NO": "naphtha", "K": "kero", "PA1": "kero", "D": "diesel", "PA2": "diesel", "A": "vgo", "L": "vgo",
          "PA4": "vgo", "HV": "vgo", "PA5": "vgo", "V": "residue"}
FUEL_PRICE, FURNACE_EFF, HOURS = 5.0, 0.85, 8000      # as in economics.py


def design_crude_yields():
    """The model's crude on the assay project's five cuts (wt %, dry basis)."""
    temps = [c[1] for c in assay.FINE]
    edges = [150.0] + [(a + b) / 2 for a, b in zip(temps, temps[1:])] + [850.0]
    light = sum(v for k, v in assay.REAL_WT.items() if k not in ("Water", "Sodium Chloride"))
    dry = 100 - assay.REAL_WT["Water"] - assay.REAL_WT["Sodium Chloride"]

    def boiled(t):
        return light + sum(c[3] * min(1.0, max(0.0, (t - lo) / (hi - lo)))
                           for lo, hi, c in zip(edges, edges[1:], assay.FINE))

    points = [0, boiled(150), boiled(230), boiled(350), boiled(550), dry]
    return {cut: 100 * (b - a) / dry for cut, a, b in zip(CUTS, points, points[1:])}


def load_network():
    network = json.load(open(os.path.join(HERE, "hx_network.json")))["exchangers"]
    flows = stream_data()
    for e in network:
        e["name"] = flows[e["n"]][0]
        q = e["Q"]
        e["C_hot"], e["C_cold"] = q / (e["Th_in"] - e["Th_out"]), q / (e["Tc_out"] - e["Tc_in"])     # kW/K
        d1, d2 = e["Th_in"] - e["Tc_out"], e["Th_out"] - e["Tc_in"]
        e["UA"] = q / (d1 if abs(d1 - d2) < 1e-6 else (d1 - d2) / math.log(d1 / d2))
    text = open(os.path.join(ROOT, "heat_integration_report.txt"), encoding="utf-8").read()
    trims = [float(p.split()[-1]) for p in re.search(r"TRIM HEATERS \(kW\): (.*)", text).group(1).split(",")]
    sections = {}
    for name, trim in zip(("C1", "C2", "C3"), trims):
        units = sorted((e for e in network if e["c"] == name), key=lambda e: e["Tc_in"])
        sections[name] = dict(units=units, inlet=units[0]["Tc_in"],
                              target=units[-1]["Tc_out"] + trim / units[-1]["C_cold"])
    return network, sections


def solve(network, sections, ratio):
    """Network temperatures with each hot stream's flow multiplied by ratio[cut]."""
    chains = {}
    for e in sorted(network, key=lambda e: -e["Th_in"]):
        chains.setdefault(e["h"], []).append(e)
    hot_out = {e["n"]: e["Th_out"] for e in network}
    for _ in range(200):
        duty, heater, surplus, change = {}, {}, {}, 0.0
        for name, section in sections.items():
            t_cold = section["inlet"]
            for e in section["units"]:
                chain = chains[e["h"]]
                i = chain.index(e)
                t_hot = e["Th_in"] if i == 0 else hot_out[chain[i - 1]["n"]]
                c_hot, c_cold = e["C_hot"] * ratio[CUT_OF[e["h"]]], e["C_cold"]
                if e["h"] == "NO":                      # condensing overhead: limited by the vapour and by the area
                    area_limit = c_cold * (1 - math.exp(-e["UA"] / c_cold)) * max(0.0, t_hot - t_cold)
                    q = min(e["Q"] * ratio["naphtha"], area_limit)
                    new_hot_out = e["Th_out"]
                elif c_hot <= 0:                        # the crude has none of this cut
                    q, new_hot_out = 0.0, t_hot
                else:                                  # counter-current effectiveness-NTU
                    c_min, c_max = sorted((c_hot, c_cold))
                    ntu, cr = e["UA"] / c_min, c_min / c_max
                    if abs(1 - cr) < 1e-9:
                        eff = ntu / (1 + ntu)
                    else:
                        x = math.exp(-ntu * (1 - cr))
                        eff = (1 - x) / (1 - cr * x)
                    q = eff * c_min * max(0.0, t_hot - t_cold)
                    new_hot_out = t_hot - q / c_hot
                change = max(change, abs(new_hot_out - hot_out[e["n"]]))
                hot_out[e["n"]] = new_hot_out
                duty[e["n"]] = q
                t_cold += q / c_cold
            heater[name] = max(0.0, section["target"] - t_cold) * section["units"][-1]["C_cold"]
            surplus[name] = max(0.0, t_cold - section["target"]) * section["units"][-1]["C_cold"]
        if change < 1e-6:
            break
    return duty, heater, surplus


def predicted_yields(crude_name):
    """Yields estimated from the four lab tests by a model that never saw this crude, or None."""
    sys.path.insert(0, PREDICTOR_SRC)
    try:
        import common as C
        from models import Ensemble
    except ImportError:
        return None
    df = C.load(DATA_DIR)
    row = df.index[df.crude == crude_name][0]
    train = (df.group != df.group[row]).to_numpy()
    X, Y = C.features(df), C.to_model_space(df)
    estimate = Ensemble().fit(X[train], Y[train]).predict(X[[row]])
    values = C.from_model_space(estimate, df.iloc[[row]])[0]
    return dict(zip(CUTS, values[:5]))


def main():
    network, sections = load_network()
    base = design_crude_yields()
    with open(os.path.join(DATA_DIR, "combined.csv"), encoding="utf-8-sig") as f:
        assays = {r["crude"]: r for r in csv.DictReader(f)}

    cases = [("Design crude", "assay", base)]
    for label, key in CRUDES:
        actual = {c: float(assays[key][c + "_yield_wt"]) for c in CUTS}
        cases.append((label, "assay", actual))
        guess = predicted_yields(key)
        if guess:
            cases.append((label, "4 tests", guess))

    lines = ["PREHEAT TRAIN WITH A DIFFERENT CRUDE (same exchangers, same crude mass flow)", "",
             "%-24s %-8s" % ("Crude", "yields") + "".join("%9s" % c for c in CUTS)
             + "%11s %11s %14s" % ("recovered", "heaters", "fuel cost")]
    reference = None
    for label, source, yields in cases:
        duty, heater, surplus = solve(network, sections, {c: yields[c] / base[c] for c in CUTS})
        total = sum(heater.values())
        useful = sum(duty.values()) - sum(surplus.values())     # heat above a section's target is no use
        if reference is None:
            reference = total
        extra = (total - reference) / 1000 / FURNACE_EFF * HOURS * 3600 / 1000 * FUEL_PRICE / 1e6   # M$/year
        lines.append("%-24s %-8s" % (label, source) + "".join("%9.1f" % yields[c] for c in CUTS)
                     + "%8.1f MW %8.1f MW %+8.1f M$/yr" % (useful / 1000, total / 1000, extra))
        print("  ", label, source, "heaters by section (MW):", {k: round(v / 1000, 1) for k, v in heater.items()},
              "surplus:", {k: round(v / 1000, 1) for k, v in surplus.items() if v > 1})
    lines += ["", "yields in wt %%.  fuel cost = change from the design crude at $%g/GJ, %.0f %% furnace efficiency."
              % (FUEL_PRICE, 100 * FURNACE_EFF),
              "Assumes draw temperatures, exchanger UA and crude properties do not change with the crude."]
    open(os.path.join(ROOT, "crude_switch_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
