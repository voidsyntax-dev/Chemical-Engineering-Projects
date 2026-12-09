"""Crude/product heat-recovery network built into the DWSIM flowsheet.

The network (hx_network.json, written by hen_design.py) comes from the pinch targeting + exchanger-level design on the REAL tower
draw states (draw temperature, tray pressure, pumparound duty), not on flash-zone temperatures.  Hot-side feeds are copies of the
solved tower draw streams (hot_streams.json); pumparound circuits are closed loops, so their hot sides are fixed circulation
streams that carry the tower's pumparound duty.  The copies break the structural recycle (preheat -> tower -> draws -> preheat)
that DWSIM's solver cannot order; a hot stream used a second time is torn with a copy updated between passes.
"""
import json, os
from flowsheet_tools import *

HERE = os.path.dirname(os.path.abspath(__file__))
HOT_NAME = {"K": "Kerosene", "D": "Diesel", "A": "AGO", "L": "LVGO", "HV": "HVGO", "V": "Vacuum Residue", "NO": "Atm overhead",
            "PFO": "PF overhead", "PA1": "PA-1 kerosene", "PA2": "PA-2 diesel", "PA4": "PA-4 LVGO", "PA5": "PA-5 HVGO"}
TOWER_STREAM = {"K": "Kerosene Draw", "D": "Diesel Draw", "A": "AGO Draw", "L": "LVGO Draw", "HV": "HVGO Draw",
                "V": "Vacuum Residue Draw", "NO": "Atm OVHD Top", "PFO": "PF Overhead"}
PRODUCT = {"K": "Kerosene", "D": "Diesel", "A": "AGO", "L": "LVGO", "HV": "HVGO", "V": "Vacuum Residue"}
PRODUCT_T = {"K": 60.0, "D": 70.0, "A": 90.0, "L": 90.0, "HV": 130.0, "V": 200.0}
COOLER_TAG = {"K": ("Kerosene Cooler", "Ck", "Ek"), "D": ("Diesel Cooler", "Cd", "Ed"), "A": ("AGO Cooler", "Ca", "Ea"),
              "L": ("LVGO Cooler", "C-LVGO", "E-LVGO"), "HV": ("HVGO Cooler", "C-HVGO", "E-HVGO"), "V": ("VR Cooler", "C-VR", "E-VR")}
CROSS = {"C1": "crude", "C2": "desalted crude", "C3": "stab. crude"}
ATM_COIL_T = 365.0                     # atmospheric furnace outlet, deg C
DESALTER_PRE_T = 160.0                # crude temperature before the wash-water mixer (desalter runs ~138 C after mixing), deg C
FH_OUT_T = 252.0                      # FH-100 outlet = pre-fractionator feed, deg C


def load_network():
    path = os.path.join(HERE, "hx_network.json")
    return json.load(open(path)) if os.path.exists(path) else None


def uses(h):
    net = load_network()
    return bool(net) and any(r["h"] == h for r in net["exchangers"])


def exchanger(P, tag, hot_in, hot_out, cold_in, cold_out, tc_out_c, dPh_bar, dPc_bar, th_out_c=None):
    hx = P.add(OT.HeatExchanger, tag)
    P.connect(hot_in, hx, 0, 0)
    P.connect(cold_in, hx, 0, 1)
    P.connect(hx, hot_out, 0, 0)
    P.connect(hx, cold_out, 1, 0)
    if th_out_c is not None:               # hot-side outlet specified, cold-side outlet calculated
        set_enum(hx, "CalculationMode", "CalcTempColdOut")
        hx.HotSideOutletTemperature = th_out_c + 273.15
    else:
        set_enum(hx, "CalculationMode", "CalcTempHotOut")
        hx.ColdSideOutletTemperature = tc_out_c + 273.15
    hx.HotSidePressureDrop = dPh_bar * 1e5
    hx.ColdSidePressureDrop = dPc_bar * 1e5
    return hx


def integrate(P, S, U, E):
    net = load_network()
    hot = json.load(open(os.path.join(HERE, "hot_streams.json")))
    ex_list = sorted(net["exchangers"], key=lambda r: r["n"])
    used = {r["h"] for r in ex_list}
    cur = {}                                  # current hot-stream object per hot id
    for h, d in hot.items():
        if h in ("PFO", "NO") and h not in used:
            continue
        if d["pa"] and h not in used:
            continue
        cur[h] = P.stream("HOT %s (draw copy)" % HOT_NAME[h], d["T_in"], d["P"], d["kg_h"], d["w"])
        S["HOT copy " + h] = cur[h]
        if not d["pa"]:       # real product / overhead streams are linked to the tower draw; pumparounds are closed loops
            U["RC-" + h] = recycle(P, P.objs[TOWER_STREAM[h]], cur[h], "RC %s draw" % HOT_NAME[h])
    cold_in = {"C1": S["Crude Oil P"], "C2": S["Desalted Crude"], "C3": S["Stabilised Crude P"]}
    hx_obj, inter, prev_out, nuse = {}, [], {}, {}
    last_c2 = max(r["n"] for r in ex_list if r["c"] == "C2")
    for r in ex_list:
        h, c, n = r["h"], r["c"], r["n"]
        dPh = 0.7 if hot[h]["pa"] else 0.5
        hot_out = S["Atm OVHD HX"] if h == "NO" else P.stream("HX%d %s out" % (n, HOT_NAME[h]))
        cold_out = S["Crude Oil H1"] if (c == "C2" and n == last_c2) else P.stream("HX%d %s out" % (n, c + " crude"))   # FH-100 is the final C2 heater
        if h in prev_out:
            # a later use of an already-used hot stream: tear it with a feed copy updated between passes
            d = hot[h]
            nuse[h] = nuse.get(h, 0) + 1
            cp = P.stream("HX%d %s in (tear copy)" % (n, HOT_NAME[h]), r["Th_in"], max(d["P"] - 0.5 * nuse[h], 0.3), d["kg_h"], d["w"])
            inter.append((cp, prev_out[h]))
            U["RCT%d" % n] = recycle(P, prev_out[h], cp, "RC HX%d %s tear" % (n, HOT_NAME[h]))
            cur[h] = cp
        # hot-side outlet temperature is the design variable (duty = hot-stream enthalpy change); cold outlet is calculated, so the
        # solver never has to satisfy an infeasible cold-side target when upstream temperatures move slightly
        hx = exchanger(P, "H%d %s / %s" % (n, HOT_NAME[h], CROSS[c]), cur[h], hot_out, cold_in[c], cold_out, None, dPh, 0.5,
                       th_out_c=r["Th_out"])
        U["HX%d" % n] = hx
        hx_obj[n] = hx
        prev_out[h] = hot_out
        cur[h] = hot_out
        cold_in[c] = cold_out
    # trim heaters on each cold train and hand-offs to the existing flowsheet streams
    U["E-100"], E["E0"] = heater(P, "E-100 Preheat Trim", cold_in["C1"], S["Crude Oil Pre"], T=DESALTER_PRE_T, dP=0.5)
    U["E-102"], E["E10"] = heater(P, "E-102 Atm Furnace Trim", cold_in["C3"], S["Stabilised Crude H1"], T=ATM_COIL_T, dP=4.0)
    # product trim coolers (same names / product streams as the utility-cooled case)
    for h, p in PRODUCT.items():
        tag, uk, ek = COOLER_TAG[h]
        if h not in cur:                       # product not exchanged: still needs its own copy for the rundown cooler
            d = hot[h]
            cur[h] = P.stream("HOT %s (draw copy)" % HOT_NAME[h], d["T_in"], d["P"], d["kg_h"], d["w"])
            U["RC-" + h] = recycle(P, P.objs[TOWER_STREAM[h]], cur[h], "RC %s draw" % HOT_NAME[h])
        U[uk], E[ek] = heater(P, tag, cur[h], S[p], T=PRODUCT_T[h], dP=0.2, cooler=True)
    return hx_obj, inter


def update_tears(inter):
    '''Copy upstream hot-outlet temperatures onto the tear feeds; return the largest change (K).'''
    worst = 0.0
    for cp, src in inter:
        t_new = src.Phases[0].Properties.temperature
        t_old = cp.Phases[0].Properties.temperature
        if src.Calculated and t_new is not None and t_new > 0:
            worst = max(worst, abs(t_new - t_old))
            cp.Phases[0].Properties.temperature = t_new
    return worst


