"""Print tower draw states and pumparound duties of a saved model.  usage: inspect_model.py [file.dwxmz]"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from dwlib import *
f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Crude_Vacuum_Refinery.dwxmz")
fs = Automation3().LoadFlowsheet2(f)
by = {o.GraphicObject.Tag: o.GetAsObject() for o in fs.SimulationObjects.Values}


def st(t):
    s = by[t]; p = s.Phases[0].Properties
    vf = s.Phases[2].Properties.molarfraction if s.Phases[2] is not None else None
    return "%-30s T=%7.1f C  P=%6.2f bar  %9.0f kg/h  H=%7.1f kJ/kg  vap=%s" % (
        t, p.temperature - 273.15, p.pressure / 1e5, (p.massflow or 0) * 3600, p.enthalpy or 0, None if vf is None else round(vf, 3))


for t in ("Atm Flash", "Atm Feed", "Atm Residue", "Atm Kerosene Hot", "Kerosene Draw", "Atm Diesel Hot", "Diesel Draw", "Atm AGO Hot", "AGO Draw",
          "Atm OVHD Hot", "Atm OVHD Top", "PF Overhead Hot", "PF Overhead", "VDU Flash Zone", "VDU LVGO Hot", "LVGO Draw", "VDU HVGO Hot", "HVGO Draw",
          "Vacuum Residue Hot", "Vacuum Residue Draw", "Kerosene", "Diesel", "AGO", "LVGO", "HVGO", "Vacuum Residue"):
    if t in by:
        print(st(t))
print("\nduties (kW, + removed for coolers)")
for k, u in by.items():
    if k.startswith(("PA-", "VR Bottoms", "Atm Top", "PF Top", "Kerosene Cooler", "Diesel Cooler", "AGO Cooler", "LVGO Cooler", "HVGO Cooler", "VR Cooler", "Atm Condenser", "PF Condenser")):
        try:
            print("%-30s %10.0f" % (k, u.DeltaQ))
        except Exception:
            pass
