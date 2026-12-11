"""Screening economics of the crude preheat train -> economics_report.txt

Compares the heat-integrated plant with the utility-heated base case (no heat
recovery).  Run rate_preheat_train.py first: shells, areas and crude pressure
drops are read from its report.
"""
import json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

# ------------------------------------------------------------------ assumptions
HOURS = 8000                    # operating hours per year
FURNACE_EFF = 0.85              # fired heater efficiency
FUEL_PRICE = 5.0                # US$ per GJ of fuel fired
CO2_PER_GJ = 56.1               # kg CO2 per GJ, natural gas (IPCC)
POWER_PRICE = 0.08              # US$ per kWh
PUMP_EFF = 0.70
CRUDE_M3_S = 0.20               # about 160 kg/s at about 800 kg/m3
# purchased cost of a U-tube exchanger, Towler & Sinnott: a + b*A^n, US$ of January 2010, A in m2 per shell
COST_A, COST_B, COST_N = 28000.0, 54.0, 1.2
CEPCI_2010, CEPCI_NOW = 532.9, 800.0
INSTALL_FACTOR = 3.5            # purchased -> installed (piping, foundations, instruments, labour)


def read(name):
    return open(os.path.join(ROOT, name), encoding="utf-8").read()


def exchangers():
    """(number, shells, total area m2) for every exchanger; H11 uses the original area estimate."""
    rows = [(int(n), int(s) * int(p), float(a)) for n, s, p, a in re.findall(
        r"^H(\d+) .*? (\d+)S x (\d+)P\s+[\d.]+\s+\w+\s+\d+\s+\d+\s+(\d+)", read("exchanger_rating_report.txt"), re.M)]
    network = json.load(open(os.path.join(HERE, "hx_network.json")))
    rated = {r[0] for r in rows}
    for e in network["exchangers"]:
        if e["n"] not in rated:
            rows.append((e["n"], max(1, math.ceil(e["A_m2"] / 500)), e["A_m2"]))
    assert len(rows) == len(network["exchangers"]), "could not read every exchanger from the report"
    return rows


def installed_cost(rows):
    purchased = sum(shells * (COST_A + COST_B * (area / shells) ** COST_N) for _, shells, area in rows)
    return purchased * CEPCI_NOW / CEPCI_2010 * INSTALL_FACTOR


def main():
    base_kw = float(re.search(r"BASE_HEATER_KW = ([\d.]+)", open(os.path.join(HERE, "build_refinery.py"), encoding="utf-8").read()).group(1))
    trim = re.search(r"TRIM HEATERS \(kW\): (.*)", read("heat_integration_report.txt")).group(1)
    remaining_kw = sum(float(part.split()[-1]) for part in trim.split(","))
    saved_kw = base_kw - remaining_kw
    fuel_gj = saved_kw / FURNACE_EFF * HOURS * 3600 / 1e6
    dp_bar = sum(float(v) for v in re.findall(r"([\d.]+) bar   \(budget", read("exchanger_rating_report.txt")))
    pump_kw = dp_bar * 1e5 * CRUDE_M3_S / PUMP_EFF / 1000
    pump_cost = pump_kw * HOURS * POWER_PRICE
    rows = exchangers()
    capex = installed_cost(rows)

    def case(price, capital):
        net = fuel_gj * price - pump_cost
        return net, capital / net

    net, payback = case(FUEL_PRICE, capex)
    lines = [
        "PREHEAT TRAIN - screening economics (against the base case with no heat recovery)", "",
        "Heater duty            %6.1f MW -> %.1f MW, saving %.1f MW" % (base_kw / 1000, remaining_kw / 1000, saved_kw / 1000),
        "Fuel saved             %6.2f million GJ per year" % (fuel_gj / 1e6),
        "Fuel cost saved        %6.1f million US$ per year" % (fuel_gj * FUEL_PRICE / 1e6),
        "Extra pumping power    %6.2f million US$ per year (%.0f kW)" % (pump_cost / 1e6, pump_kw),
        "Net saving             %6.1f million US$ per year" % (net / 1e6),
        "Installed cost         %6.1f million US$ (%d shells, %.0f m2)" % (capex / 1e6, sum(r[1] for r in rows), sum(r[2] for r in rows)),
        "Simple payback         %6.1f years" % payback,
        "CO2 avoided            %6.0f thousand tonnes per year" % (fuel_gj * CO2_PER_GJ / 1e6),
        "", "Payback in years if the assumptions change:",
        "%-24s %12s %12s %12s" % ("", "cost x0.7", "cost x1", "cost x1.5"),
    ]
    for price in (3.0, 5.0, 10.0):
        lines.append("%-24s %12.1f %12.1f %12.1f" % ("fuel $%g per GJ" % price, *(case(price, capex * f)[1] for f in (0.7, 1.0, 1.5))))
    lines += ["", "Assumptions: %d h/year, furnace efficiency %.0f %%, fuel $%g/GJ, power $%g/kWh, installation factor %g,"
              % (HOURS, 100 * FURNACE_EFF, FUEL_PRICE, POWER_PRICE, INSTALL_FACTOR),
              "Towler & Sinnott exchanger cost escalated from CEPCI %g to %g.  H11 is costed on its original area estimate."
              % (CEPCI_2010, CEPCI_NOW),
              "Not included: savings in cooling duty, smaller furnaces, maintenance and cleaning."]
    open(os.path.join(ROOT, "economics_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
