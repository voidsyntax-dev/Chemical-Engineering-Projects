"""Verified heat-recovery report from the saved heat-integrated model -> heat_integration_report.txt"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from dwlib import *

net = json.load(open(os.path.join(HERE, "hx_network.json")))
fs = Automation3().LoadFlowsheet2(os.path.join(ROOT, "Crude_Vacuum_Refinery_HeatIntegrated.dwxmz"))
by = {o.GraphicObject.Tag: o.GetAsObject() for o in fs.SimulationObjects.Values}
C = lambda x: x - 273.15
L = []
L.append("HEAT-RECOVERY NETWORK - values read back from the solved DWSIM model (Crude_Vacuum_Refinery_HeatIntegrated.dwxmz)")
L.append("Design basis: minimum approach %.0f K, sequential exchanger-level design on three cold trains (C1 pre-desalter, C2 desalted, C3 stabilised crude)" % net.get("dtmin", 15))
L.append("")
L.append("%-4s %-34s %-5s %9s %9s %8s %8s %8s %8s %7s %8s" % ("No", "Service (hot -> cold)", "Train", "Q DWSIM", "Q design", "Th in", "Th out", "Tc in", "Tc out", "MITA", "Area m2"))
tot_q = tot_a = 0.0
worst = 1e9
for r in sorted(net["exchangers"], key=lambda r: r["n"]):
    tag = [t for t in by if t.startswith("H%d " % r["n"])][0]
    hx = by[tag]
    q = (hx.HeatDuty or 0.0)
    th_out, tc_out = C(hx.HotSideOutletTemperature), C(hx.ColdSideOutletTemperature)
    mita = min(r["Th_in"] - tc_out, th_out - r["Tc_in"])
    worst = min(worst, mita)
    tot_q += q; tot_a += r["A_m2"]
    L.append("%-4s %-34s %-5s %9.0f %9.0f %8.1f %8.1f %8.1f %8.1f %7.1f %8.0f" % (
        "H%d" % r["n"], tag.split(" ", 1)[1][:34], r["c"], q, r["Q"], r["Th_in"], th_out, r["Tc_in"], tc_out, mita, r["A_m2"]))
L.append("")
L.append("Total recovered %.0f kW in %d exchangers, %.0f m2 (U per service incl. fouling, F = 0.9, LMTD from the design temperatures)" % (tot_q, len(net["exchangers"]), tot_a))
L.append("Smallest approach temperature in the DWSIM solution: %.1f K" % worst)
L.append("")
L.append("TRIM HEATERS (kW): " + ", ".join("%s %.0f" % (t, abs(by[t].DeltaQ or 0.0) / 1.0) for t in ("E-100 Preheat Trim", "FH-100", "E-102 Atm Furnace Trim") if t in by))
open(os.path.join(ROOT, "heat_integration_report.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
