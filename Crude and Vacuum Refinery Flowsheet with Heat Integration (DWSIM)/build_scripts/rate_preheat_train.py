"""Design the crude preheat exchangers with the Shell-and-Tube tool (screening level).

Duties, temperatures and flows come from the solved DWSIM model.  Density,
viscosity and conductivity are NOT taken from DWSIM: its values for the
pseudo-components are not physical (e.g. residue denser than 2000 kg/m3), so
they are estimated from specific gravity and temperature below.

usage: python rate_preheat_train.py [viscosity_multiplier]
needs numpy and scipy (see the heat exchanger project's requirements.txt)
"""
import json, math, os, sys, zipfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "Shell and Tube heat exchanger design", "src"))
import assay
from she.geometry import BundleGeometry
from she.properties import FluidProperties
from she.rating import DesignConstraints, RatingInput, solve_design

# ------------------------------------------------------------------ assumptions
TUBE_OD, TUBE_ID, PITCH, LAYOUT, TUBE_LENGTH = 0.0254, 0.0212, 0.03175, "square", 6.096
WALL_K = 45.0                                   # carbon steel, W/m/K
MAX_DP_PA = 100_000.0                           # per shell, each side
MAX_SHELL_M = 1.5
MAX_SERIES, MAX_BANKS = 8, 4
PATHS = 2                                       # the crude is split into this many identical parallel paths
# crude pressure each section can afford, bar, from the pressures in build_refinery.py:
#   C1: pump 18 - desalter inlet valve 1 - desalted crude 13
#   C2: desalted crude 13 - furnace FH-100 3 - preflash feed 4.5
#   C3: pump 10 - furnace E-102 4 - atmospheric flash zone 2.2 (rounded down)
CRUDE_BUDGET_BAR = {"C1": 4.0, "C2": 5.5, "C3": 3.5}
# kinematic viscosity anchors: (T1 C, cSt, T2 C, cSt), typical values for a heavy sour crude and its cuts
VISCOSITY = {
    "crude": (40, 20.0, 100, 5.5), "K": (40, 1.4, 100, 0.70), "D": (40, 4.0, 100, 1.5),
    "A": (40, 10.0, 100, 2.7), "L": (40, 18.0, 100, 3.6), "HV": (40, 110.0, 100, 10.0),
    "V": (100, 2500.0, 135, 400.0),
}
# fouling resistance, m2K/W (typical TEMA-style values)
FOULING = {"crude": 0.0005, "K": 0.0002, "D": 0.0004, "A": 0.0005, "L": 0.0005, "HV": 0.0007, "V": 0.0018}
PUMPAROUND = {"PA1": "K", "PA2": "D", "PA4": "L", "PA5": "HV"}


def stream_data():
    """Mass flow (kg/s) of the hot and cold stream of every exchanger, read from the saved model."""
    z = zipfile.ZipFile(os.path.join(ROOT, "Crude_Vacuum_Refinery_HeatIntegrated.dwxmz"))
    root = ET.parse(z.open(z.namelist()[0])).getroot()
    objects = root.find("GraphicObjects")
    sims = {s.findtext("Name"): s for s in root.find("SimulationObjects")}

    def mass_flow(object_id):
        for phase in sims[object_id].find("Phases"):
            if phase.findtext("Name") == "Mixture":
                props = [c for c in phase if c.tag == "Properties" and len(c)][-1]
                return float(props.findtext("massflow"))

    flows = {}
    for g in objects:
        tag = g.findtext("Tag") or ""
        if g.findtext("ObjectType") == "HeatExchanger" and tag.startswith("H"):
            inlets = [c.get("AttachedFromObjID") for c in g.find("InputConnectors") if c.get("IsAttached") == "true"]
            flows[int(tag.split()[0][1:])] = (tag.split(" ", 1)[1], mass_flow(inlets[0]), mass_flow(inlets[1]))
    return flows


def specific_gravity(weights):
    sg = dict(assay.SG_REAL)
    sg.update({p[0]: p[2] for p in assay.COARSE})
    used = {k: v for k, v in weights.items() if k in sg and v > 0}
    return sum(used.values()) / sum(v / sg[k] for k, v in used.items())


def properties(kind, sg, temp_c, cp, viscosity_multiplier):
    rho15 = sg * 999.0
    alpha = 613.9723 / rho15 ** 2                      # API MPMS 11.1 thermal expansion, crude oils
    dt = temp_c - 15.0
    rho = rho15 * math.exp(-alpha * dt * (1 + 0.8 * alpha * dt))
    t1, v1, t2, v2 = VISCOSITY[kind]                   # Walther / ASTM D341 interpolation
    w = lambda v: math.log10(math.log10(v + 0.7))
    x = lambda t: math.log10(t + 273.15)
    slope = (w(v2) - w(v1)) / (x(t2) - x(t1))
    nu = 10 ** (10 ** (w(v1) + slope * (x(temp_c) - x(t1)))) - 0.7
    k = 0.117 / sg * (1 - 0.00054 * temp_c)            # petroleum liquids (Cragoe)
    return FluidProperties(temp_c + 273.15, rho, cp, nu * viscosity_multiplier * rho * 1e-6, k)


def design_service(e, hot_kind, hot_sg, hot_flow, cold_sg, cold_flow, viscosity_multiplier, crude_budget_pa):
    """Smallest total area over series/parallel arrangements and both side allocations.

    ``crude_budget_pa`` is the crude pressure drop allowed through all the series shells of this service.
    """
    q = e["Q"] * 1000.0
    cp_hot = q / (hot_flow * (e["Th_in"] - e["Th_out"]))
    cp_cold = q / (cold_flow * (e["Tc_out"] - e["Tc_in"]))
    base = BundleGeometry(0.6, TUBE_OD, PITCH, 100, baffle_spacing_m=0.2, tube_layout=LAYOUT)
    best, fewest = None, None
    arrangements = sorted(((s * PATHS * b, s, PATHS * b)
                           for s in range(1, MAX_SERIES + 1) for b in range(1, MAX_BANKS + 1)))
    for shells, series, parallel in arrangements:
        if fewest is not None and shells > fewest + 3:      # allow a few extra shells if they save area
            break
        crude_limit = min(MAX_DP_PA, crude_budget_pa / series)
        for hot_on_shell in (True, False):
            limits = DesignConstraints(
                max_tube_pressure_drop_pa=crude_limit if hot_on_shell else MAX_DP_PA,
                max_shell_pressure_drop_pa=MAX_DP_PA if hot_on_shell else crude_limit,
                max_shell_diameter_m=MAX_SHELL_M)
            solutions = []
            for i in range(series):                         # shell 0 is at the hot end
                th_in = e["Th_in"] - i * (e["Th_in"] - e["Th_out"]) / series
                th_out = th_in - (e["Th_in"] - e["Th_out"]) / series
                tc_out = e["Tc_out"] - i * (e["Tc_out"] - e["Tc_in"]) / series
                tc_in = tc_out - (e["Tc_out"] - e["Tc_in"]) / series
                hot = properties(hot_kind, hot_sg, (th_in + th_out) / 2, cp_hot, viscosity_multiplier)
                cold = properties("crude", cold_sg, (tc_in + tc_out) / 2, cp_cold, viscosity_multiplier)
                tube, shell = (cold, hot) if hot_on_shell else (hot, cold)
                tube_flow, shell_flow = (cold_flow, hot_flow) if hot_on_shell else (hot_flow, cold_flow)
                tube_foul = FOULING["crude"] if hot_on_shell else FOULING[hot_kind]
                shell_foul = FOULING[hot_kind] if hot_on_shell else FOULING["crude"]
                try:
                    case = RatingInput(q / shells, th_in + 273.15, th_out + 273.15, tc_in + 273.15, tc_out + 273.15,
                                       tube, shell, tube_flow / parallel, shell_flow / parallel, TUBE_LENGTH, TUBE_ID,
                                       wall_conductivity_w_m_k=WALL_K, fouling_inner_m2_k_w=tube_foul,
                                       fouling_outer_m2_k_w=shell_foul, hot_on_shell_side=hot_on_shell)
                    solutions.append(solve_design(case, base, 2, limits))
                except (RuntimeError, ValueError):
                    break
            if len(solutions) < series:
                continue
            area = parallel * sum(s.rating.area_m2 for s in solutions)
            if fewest is None:
                fewest = shells
            if best is None or area < best["area"] * 0.999:
                best = dict(
                    series=series, parallel=parallel, area=area, hot_on_shell=hot_on_shell,
                    u=sum(s.rating.overall_u_w_m2_k * s.rating.area_m2 for s in solutions) * parallel / area,
                    shell_id=max(s.geometry.shell_inner_diameter_m for s in solutions),
                    tube_dp=sum(s.rating.tube_pressure_drop_pa for s in solutions) / 1000,
                    shell_dp=sum(s.rating.shell_pressure_drop_pa for s in solutions) / 1000,
                    margin=any(s.rating.tube_h_margin_applied > 0 for s in solutions),
                )
    return best


def main():
    multiplier = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    network = json.load(open(os.path.join(HERE, "hx_network.json")))
    hot_streams = json.load(open(os.path.join(HERE, "hot_streams.json")))
    flows = stream_data()
    crude_sg = assay.bulk()["sg_dry"]
    lines = ["PREHEAT TRAIN - exchangers designed with the Shell-and-Tube tool (screening level)",
             "25.4 mm tubes on 31.75 mm square pitch, 6.1 m long, max %.1f m shell, max %.0f kPa per shell per side, viscosity x%g"
             % (MAX_SHELL_M, MAX_DP_PA / 1000, multiplier),
             "Crude split into %d parallel paths; each section's pressure budget is shared between its exchangers by area." % PATHS, "",
             "%-4s %-31s %7s %9s %6s %6s %8s %8s %7s %6s %7s %7s" % (
                 "No", "Service", "Q MW", "Shells", "ID m", "Hot in", "U tool", "U assume", "A tool", "A old", "dPt kPa", "dPs kPa")]
    tool_area = old_area = 0.0
    shells = 0
    crude_dp = {}                                           # kPa along each crude section
    section_area = {}                                       # used to share out each section's pressure budget
    for e in network["exchangers"]:
        if e["h"] not in ("NO", "PFO"):
            section_area[e["c"]] = section_area.get(e["c"], 0.0) + e["A_m2"]
    for e in sorted(network["exchangers"], key=lambda r: r["n"]):
        name, hot_flow, cold_flow = flows[e["n"]]
        label = "H%d" % e["n"]
        if e["h"] in ("NO", "PFO"):
            lines.append("%-4s %-31s %7.1f   not rated: condensing vapour, the tool handles liquids only" % (label, name, e["Q"] / 1000))
            continue
        kind = PUMPAROUND.get(e["h"], e["h"])
        sg = specific_gravity(hot_streams[e["h"]]["w"])
        budget_pa = CRUDE_BUDGET_BAR[e["c"]] * 1e5 * e["A_m2"] / section_area[e["c"]]
        best = design_service(e, kind, sg, hot_flow, crude_sg, cold_flow, multiplier, budget_pa)
        if best is None:
            lines.append("%-4s %-31s %7.1f   no feasible design within the limits" % (label, name, e["Q"] / 1000))
        else:
            tool_area += best["area"]
            old_area += e["A_m2"]
            shells += best["series"] * best["parallel"]
            crude_dp[e["c"]] = crude_dp.get(e["c"], 0.0) + best["tube_dp" if best["hot_on_shell"] else "shell_dp"]
            lines.append("%-4s %-31s %7.1f %9s %6.2f %6s %8.0f %8.0f %7.0f %6.0f %7.0f %7.0f%s" % (
                label, name, e["Q"] / 1000, "%dS x %dP" % (best["series"], best["parallel"]), best["shell_id"],
                "shell" if best["hot_on_shell"] else "tube", best["u"], e["U"], best["area"], e["A_m2"],
                best["tube_dp"], best["shell_dp"], "  *" if best["margin"] else ""))
        print(lines[-1], flush=True)
    lines += ["", "Total for rated services: %.0f m2 in %d shells (original estimate %.0f m2)" % (tool_area, shells, old_area),
              "Shells: S = in series, P = in parallel.  dP is the total through the series shells.",
              "*  tube flow is transitional in at least one shell; the 20 % margin on tube-side h is applied.",
              "", "Crude-side pressure drop through the rated exchangers, in series:"]
    for section, label in (("C1", "before desalter"), ("C2", "desalted crude"), ("C3", "stabilised crude")):
        lines.append("  %-18s %5.1f bar   (budget %.1f bar)" % (label, crude_dp.get(section, 0) / 100, CRUDE_BUDGET_BAR[section]))
    suffix = "" if multiplier == 1 else "_visc_x%g" % multiplier
    out = os.path.join(ROOT, "exchanger_rating_report%s.txt" % suffix)
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
