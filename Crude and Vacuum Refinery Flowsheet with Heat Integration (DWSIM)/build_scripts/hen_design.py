"""Pinch-based heat-recovery network design for the crude preheat train.

Reads the solved utility-heated base case (Crude_Vacuum_Refinery.dwxmz), takes the real tower draw states / pumparound duties /
overhead streams as hot streams and the three crude segments as cold streams, builds their enthalpy-temperature curves with the
DWSIM Peng-Robinson package, then
  1. computes the minimum-hot-utility target at dTmin (problem-table / composite-curve cascade),
  2. designs the network by vertical (closest-feasible) matching of enthalpy slices, merged into exchangers,
  3. checks every exchanger against dTmin and writes hx_network.json + hot_streams.json for the flowsheet builder.
usage: hen_design.py [dTmin_K]
"""
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from dwlib import *
import assay
from build_refinery import make_plant, ATM_DRAWS, VDU_DRAWS
from heat_integration import ATM_COIL_T, DESALTER_PRE_T, FH_OUT_T

DTMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
BASE = os.path.join(ROOT, "Crude_Vacuum_Refinery.dwxmz")
SLICE_KW = 250.0

fs0 = Automation3().LoadFlowsheet2(BASE)
by = {o.GraphicObject.Tag: o.GetAsObject() for o in fs0.SimulationObjects.Values}
comps = [c for c in by["Crude Oil"].Phases[0].Compounds.Keys]


def state(tag):
    s = by[tag]; p = s.Phases[0].Properties
    w = {c: (s.Phases[0].Compounds[c].MassFraction or 0.0) for c in comps}
    return dict(T=p.temperature - 273.15, P=p.pressure / 1e5, kg_h=p.massflow * 3600, w=w)


# ---------------------------------------------------------------- stream definitions
# hot: id, label, source stream (state), T_in, T_out, pa_dT (None for a real product/condensing stream), pa duty tag
HOT = [
    ("PA1", "Kerosene pumparound", "Kerosene Draw", 215.0, None, 80.0, "PA-1 Kerosene Draw Heat"),
    ("PA2", "Diesel pumparound", "Diesel Draw", 285.0, None, 90.0, "PA-2 Diesel Draw Heat"),
    ("PA4", "LVGO pumparound", "LVGO Draw", 285.0, None, 100.0, "PA-4 LVGO Draw Heat"),
    ("PA5", "HVGO pumparound", "HVGO Draw", 345.0, None, 100.0, "PA-5 HVGO Draw Heat"),
    ("K", "Kerosene", "Kerosene Draw", 215.0, 60.0, None, None),
    ("D", "Diesel", "Diesel Draw", 285.0, 70.0, None, None),
    ("A", "AGO", "AGO Draw", 335.0, 90.0, None, None),
    ("L", "LVGO", "LVGO Draw", 285.0, 90.0, None, None),
    ("HV", "HVGO", "HVGO Draw", 345.0, 130.0, None, None),
    ("V", "Vacuum Residue", "Vacuum Residue Draw", 375.0, 200.0, None, None),
    ("NO", "Atm overhead", "Atm OVHD Top", 118.0, 45.0, None, None),
    ("PFO", "PF overhead", "PF Overhead", 130.0, 55.0, None, None),
]
COLD = [
    ("C1", "crude (pre-desalter)", "Crude Oil P", 40.0, DESALTER_PRE_T, 17.0),
    ("C2", "desalted crude", "Desalted Crude", round(state("Desalted Crude")["T"], 1), FH_OUT_T, 13.0),
    ("C3", "stabilised crude", "Stabilised Crude P", round(state("Stabilised Crude P")["T"], 1), ATM_COIL_T, 7.5),
]


# ---------------------------------------------------------------- H(T) curves from DWSIM
P = make_plant()
NPT = 48
curves = {}      # id -> (T list C, cumulative kW list) ascending in T


def make_probe(sid, st, w, kg_h):
    return P.stream("probe " + sid, st["T"], st["P"], kg_h, w)


probes = {}
specs = []
for hid, label, src, tin, tout, dT, pa in HOT:
    st = state(src); st["T"] = tin
    kgh = st["kg_h"]
    probes[hid] = make_probe(hid, st, st["w"], kgh)
    specs.append((hid, tin, (tout if tout is not None else tin - dT)))
for cid, label, src, tin, tout, pbar in COLD:
    st = state(src); st["P"] = pbar
    probes[cid] = make_probe(cid, st, st["w"], st["kg_h"])
    specs.append((cid, tin, tout))
grid = {sid: [lo + (hi - lo) * i / (NPT - 1) for i in range(NPT)] for sid, lo, hi in [(s, min(a, b), max(a, b)) for s, a, b in specs]}
H = {sid: [] for sid in probes}
for i in range(NPT):
    for sid, s in probes.items():
        s.Phases[0].Properties.temperature = grid[sid][i] + 273.15
    P.solve("curve %d" % i)
    for sid, s in probes.items():
        p = s.Phases[0].Properties
        H[sid].append(p.enthalpy * p.massflow)             # kW (kJ/kg * kg/s)
curve = {}
for sid in probes:
    t, h = grid[sid], H[sid]
    base = h[0]
    hh = []
    run_ = 0.0
    for x in h:
        run_ = max(run_, x - base)
        hh.append(run_)
    curve[sid] = (t, hh)
    ok = all(curve[sid][1][i + 1] >= curve[sid][1][i] - 1e-6 for i in range(NPT - 1))
    print("curve %-4s %6.1f..%6.1f C  duty %9.0f kW  monotone=%s" % (sid, t[0], t[-1], curve[sid][1][-1], ok))


def h_of_T(sid, T):
    t, h = curve[sid]
    if T <= t[0]: return 0.0
    if T >= t[-1]: return h[-1]
    for i in range(NPT - 1):
        if t[i] <= T <= t[i + 1]:
            return h[i] + (h[i + 1] - h[i]) * (T - t[i]) / (t[i + 1] - t[i])


def T_of_h(sid, q):
    t, h = curve[sid]
    if q <= h[0]: return t[0]
    if q >= h[-1]: return t[-1]
    for i in range(NPT - 1):
        if h[i] <= q <= h[i + 1]:
            return t[i] + (t[i + 1] - t[i]) * (q - h[i]) / max(h[i + 1] - h[i], 1e-9)


# pumparound hot streams: scale flow so the pumparound duty over its dT equals the tower duty
hot_state = {}
for hid, label, src, tin, tout, dT, pa in HOT:
    st = state(src); st["T"] = tin
    if pa is not None:
        q_tower = abs(by[pa].DeltaQ)
        t, h = curve[hid]
        q_per = h[-1]
        scale = q_tower / q_per
        st["kg_h"] = st["kg_h"] * scale
        curve[hid] = (t, [x * scale for x in h])
        tout = tin - dT
    hot_state[hid] = dict(label=label, src=src, T_in=tin, T_out=tout, P=st["P"], kg_h=st["kg_h"], w=st["w"], pa=pa is not None)
HOT_IDS = [h[0] for h in HOT]
hot_curve_total = {hid: curve[hid][1][-1] for hid in HOT_IDS}
cold_total = {cid: curve[cid][1][-1] for cid, *_ in COLD}
print("hot duties (kW):", {k: round(v) for k, v in hot_curve_total.items()})
print("cold duties (kW):", {k: round(v) for k, v in cold_total.items()}, "total %.0f" % sum(cold_total.values()))

# ---------------------------------------------------------------- targeting (problem table on shifted temperatures)
def stream_segments(sid, hot):
    t, h = curve[sid]
    segs = []
    for i in range(NPT - 1):
        dq = h[i + 1] - h[i]
        if dq > 1e-9:
            segs.append((t[i], t[i + 1], dq))
    return segs


events = set()
hot_segs = {hid: stream_segments(hid, True) for hid in HOT_IDS}
cold_segs = {cid: stream_segments(cid, False) for cid, *_ in COLD}
shift_h, shift_c = DTMIN / 2.0, -DTMIN / 2.0
for hid, segs in hot_segs.items():
    for a, b, dq in segs: events.update((a - shift_h, b - shift_h))
for cid, segs in cold_segs.items():
    for a, b, dq in segs: events.update((a - shift_c, b - shift_c))
ev = sorted(events, reverse=True)
net = []          # surplus per interval (hot heat - cold heat)
for hi_, lo_ in zip(ev[:-1], ev[1:]):
    s = 0.0
    for hid, segs in hot_segs.items():
        for a, b, dq in segs:
            A, B = a - shift_h, b - shift_h
            ov_ = max(0.0, min(hi_, B) - max(lo_, A))
            if ov_ > 0: s += dq * ov_ / (B - A)
    for cid, segs in cold_segs.items():
        for a, b, dq in segs:
            A, B = a - shift_c, b - shift_c
            ov_ = max(0.0, min(hi_, B) - max(lo_, A))
            if ov_ > 0: s -= dq * ov_ / (B - A)
    net.append(s)
cas, run = [], 0.0
for s in net:
    run += s; cas.append(run)
qh_min = max(0.0, -min(cas + [0.0]))
qc_min = qh_min + run
pinch_T = None
run = qh_min
for (hi_, lo_), s in zip(zip(ev[:-1], ev[1:]), net):
    run += s
    if abs(run) < 1e-3 and pinch_T is None:
        pinch_T = lo_
tot_cold = sum(cold_total.values())
print("\nTARGET (dTmin %.0f K): minimum hot utility %.0f kW, minimum cold utility %.0f kW, max recovery %.0f kW of %.0f kW cold duty (%.1f %%)" % (
    DTMIN, qh_min, qc_min, tot_cold - qh_min, tot_cold, 100 * (tot_cold - qh_min) / tot_cold))
print("pinch (hot-scale) %s C" % (None if pinch_T is None else round(pinch_T + shift_h, 1)))

# ---------------------------------------------------------------- exchanger-level design
# Cold trains are processed hot end first (C3, C2, C1) so that a hot stream's lower-grade part can still serve a colder train.
# Inside a train the crude is followed from its inlet upwards; at each step the TIGHTEST hot stream (lowest usable inlet temperature)
# that can still deliver a worthwhile duty at dTmin is used, so high-grade heat is not spent on cold crude.
MITA = float(os.environ.get("MITA", DTMIN))
QMIN = float(os.environ.get("QMIN", 2500.0))
hot_used = {hid: 0.0 for hid in HOT_IDS}                    # kW already taken from the hot end
exch = []
cold_pos = {}


def hot_top(hid):
    tot = curve[hid][1][-1]
    return T_of_h(hid, tot - hot_used[hid]), tot - hot_used[hid]


def qmax(hid, cid, hc):
    """largest duty of a hot-stream / cold-train exchanger at the current cold position hc (kW along cold curve)."""
    T_top, htop = hot_top(hid)
    ctot = curve[cid][1][-1]
    Tc_in = T_of_h(cid, hc)
    if T_top < Tc_in + MITA or htop < 1.0:
        return 0.0
    lo, hi = 0.0, min(htop, ctot - hc)
    def ok(q):
        return T_of_h(hid, htop - q) >= Tc_in + MITA - 1e-6 and T_top >= T_of_h(cid, hc + q) + MITA - 1e-6
    if ok(hi): return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if ok(mid): lo = mid
        else: hi = mid
    return lo


for cid in ("C3", "C2", "C1"):
    hc = 0.0
    ctot = curve[cid][1][-1]
    while hc < ctot - 1.0:
        cands = []
        for hid in HOT_IDS:
            q = qmax(hid, cid, hc)
            if q >= QMIN or (q > 1.0 and q >= ctot - hc - 1.0):
                cands.append((hot_top(hid)[0], hid, q))
        if not cands:
            break
        cands.sort()
        T_top, hid, q = cands[0]
        T_ho = T_of_h(hid, hot_top(hid)[1] - q)
        exch.append(dict(h=hid, c=cid, Q=q, Th_in=T_top, Th_out=T_ho, Tc_in=T_of_h(cid, hc), Tc_out=T_of_h(cid, hc + q)))
        hot_used[hid] += q
        hc += q
    cold_pos[cid] = hc
rec = sum(e["Q"] for e in exch)
print("\nDESIGN dTmin %.0f K, min exchanger %.0f kW: %d exchangers recover %.0f kW (%.1f %% of target %.0f kW)" % (
    MITA, QMIN, len(exch), rec, 100 * rec / (tot_cold - qh_min), tot_cold - qh_min))
for n, e in enumerate(exch, 1):
    print("  X%-2d %-4s -> %s  Q=%7.0f kW  hot %6.1f -> %6.1f   cold %6.1f -> %6.1f   ends %5.1f / %5.1f K" % (
        n, e["h"], e["c"], e["Q"], e["Th_in"], e["Th_out"], e["Tc_in"], e["Tc_out"], e["Th_in"] - e["Tc_out"], e["Th_out"] - e["Tc_in"]))
print("trim heater duty per train (kW):", {c: round(curve[c][1][-1] - cold_pos[c]) for c in ("C1", "C2", "C3")}, "total %.0f" % (tot_cold - rec))
# ---------------------------------------------------------------- areas (Q / (U F LMTD)); U includes fouling resistance
U_SERVICE = {"V": 150.0, "HV": 200.0, "L": 250.0, "A": 250.0, "D": 280.0, "K": 320.0, "PA1": 350.0, "PA2": 330.0, "PA4": 320.0,
             "PA5": 300.0, "NO": 420.0, "PFO": 380.0}          # W/m2K, clean-to-fouled design values for crude exchangers
FT = 0.9


def lmtd(dt1, dt2):
    if abs(dt1 - dt2) < 1e-6: return dt1
    return (dt1 - dt2) / math.log(dt1 / dt2)


for n, e in enumerate(exch, 1):
    e["n"] = n
    dt1, dt2 = e["Th_in"] - e["Tc_out"], e["Th_out"] - e["Tc_in"]
    e["LMTD"] = lmtd(dt1, dt2)
    e["U"] = U_SERVICE[e["h"]]
    e["A_m2"] = e["Q"] * 1000.0 / (e["U"] * FT * e["LMTD"])
print("total exchanger area %.0f m2" % sum(e["A_m2"] for e in exch))
for e in exch:
    print("  H%-2d %-4s -> %s  LMTD %5.1f K  U %4.0f  A %7.0f m2" % (e["n"], e["h"], e["c"], e["LMTD"], e["U"], e["A_m2"]))
json.dump(dict(dTmin=MITA, target_hot_utility_kW=qh_min, target_recovery_kW=tot_cold - qh_min, recovered_kW=rec, exchangers=exch),
          open(os.path.join(HERE, "hx_network.json"), "w"), indent=1)
json.dump({hid: hot_state[hid] for hid in HOT_IDS}, open(os.path.join(HERE, "hot_streams.json"), "w"), indent=1)
print("wrote hx_network.json, hot_streams.json")

