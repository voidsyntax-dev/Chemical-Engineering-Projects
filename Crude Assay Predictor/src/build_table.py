"""Combine crude assay spreadsheets from four publishers into one table.

Every assay is put on the same five cuts (by boiling point, deg C):
    naphtha <150 | kerosene 150-230 | diesel 230-350 | vgo 350-550 | residue >550
Naphtha includes the dissolved gases.

Yields are read off each assay's distillation curve. Cut sulfur and density are
re-cut by interpolating cumulative sulfur mass and cumulative volume against
cumulative weight, so the totals are conserved. Viscosity is moved to 40 deg C
with the Walther equation (the basis of ASTM D341).

Usage:  python build_table.py <folder with the publisher subfolders>
Writes: combined.csv in that folder.
"""
import csv
import io
import math
import os
import re
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

BOUNDS = [150, 230, 350, 550]
CUTS = ["naphtha", "kero", "diesel", "vgo", "residue"]
GAS_DENSITY = 0.57  # g/cc, used where the gas cut has no density listed
EXCLUDE = {"CONDENSATE-BONTANG-RETURN.xlsx": "broken formulas in the publisher's file"}


# ---------- reading spreadsheets ----------

def sheets(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] == b"PK":  # xlsx, even when the file is named .xls
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True)
        return {ws.title: [list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}
    import xlrd
    wb = xlrd.open_workbook(file_contents=data)
    return {s.name: [s.row_values(i) for i in range(s.nrows)] for s in wb.sheets()}


def num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        # "<0.001" means below the detection limit: keep the limit. "24.6*" is an estimate.
        return float(str(v).strip().lstrip("<").rstrip("*").replace(",", "."))
    except ValueError:
        return None


def txt(v):
    return str(v).strip() if v is not None else ""


def cell(row, j):
    return row[j] if j < len(row) else None


def find(rows, pattern, after=0):
    for i in range(after, len(rows)):
        for j, c in enumerate(rows[i]):
            if isinstance(c, str) and re.search(pattern, c.strip(), re.I):
                return i, j
    return None


def right_cell(rows, pattern):
    """First non-empty cell to the right of a label."""
    hit = find(rows, pattern)
    if hit:
        for c in rows[hit[0]][hit[1] + 1:hit[1] + 6]:
            if txt(c):
                return c
    return None


def right(rows, pattern):
    """First number to the right of a label."""
    hit = find(rows, pattern)
    if hit:
        for c in rows[hit[0]][hit[1] + 1:hit[1] + 6]:
            if num(c) is not None:
                return num(c)
    return None


def year_of(v):
    if hasattr(v, "year"):
        return v.year
    if isinstance(v, float) and 20000 < v < 60000:  # Excel date serial
        return 1900 + int((v - 1) / 365.25)
    m = re.search(r"(19|20)\d\d", txt(v))
    return int(m.group()) if m else None


# ---------- one reader per layout ----------
# Each returns: whole-crude properties, distillation curve [(deg C, cum wt%)],
# the publisher's own back-to-back cuts [(wt%, density g/cc, sulfur wt%)],
# and viscosity points [(deg C, cSt)].

def read_equinor_exxon(sh):
    rows = sh[next(k for k in sh if k.lower().startswith("summary"))]
    cd = find(rows, r"^Cut Data")[0]

    def row(pattern):
        hit = find(rows, pattern, cd)
        return rows[hit[0]] if hit else []

    end, y, d, s = row(r"^End"), row(r"^Yield \(% ?wt"), row(r"^Density"), row(r"^Total Sul")
    unit = 1e-4 if any("ppm" in txt(c).lower() for c in s[:2]) else 1.0
    cuts = []
    for j in range(3, len(end)):
        sul = num(cell(s, j))
        cuts.append((num(cell(y, j)), num(cell(d, j)), None if sul is None else sul * unit))
        if "FBP" in txt(end[j]).upper():
            break

    curve = []
    graph = sh[next(k for k in sh if k.lower().startswith("yield graph"))]
    for r in graph:
        t, w = num(cell(r, 1)), num(cell(r, 2))
        if t is not None and w is not None:
            curve.append((t, w))

    visc = []
    for r in rows[cd:]:
        m = re.match(r"Viscosity @ *(\d+)", txt(cell(r, 1)))
        if m and num(cell(r, 2)) is not None:
            visc.append((float(m.group(1)), num(cell(r, 2))))

    whole = {
        "api": right(rows, r"^API Gravity"),
        "sulfur": right(rows, r"^Total Sul"),
        "tan": right(rows, r"^Total Acid Number"),
        "country": txt(right_cell(rows, r"^Origin:?$")),
        "year": year_of(right_cell(rows, r"^Assay Date")) or year_of(right_cell(rows, r"^Sample Date")),
    }
    return whole, curve, cuts, visc


def read_bp(sh):
    rows = sh["Summary"]
    cd = find(rows, r"^Cut Data")[0]

    def row(pattern):
        hit = find(rows, pattern, cd)
        return rows[hit[0]] if hit else []

    start, end = row(r"^Start"), row(r"^End")
    y, d, s = row(r"^Yield on crude \(% wt"), row(r"^Density"), row(r"^Total Sulph")
    # distillate cuts up to where the atmospheric residue starts, then that residue
    res = next(j for j in range(4, len(end)) if "FBP" in txt(end[j]).upper())
    split = num(start[res])
    chain = [j for j in range(3, res) if num(cell(end, j)) is not None and num(end[j]) <= split] + [res]
    cuts = [(num(cell(y, j)), num(cell(d, j)), num(cell(s, j))) for j in chain]

    curve = []
    tbp = sh["TBP Data"]
    for i, r in enumerate(tbp[:-1]):
        if txt(cell(r, 1)).startswith("TBP Cut point") and "%wt" in txt(cell(tbp[i + 1], 1)):
            for t, w in zip(r[2:], tbp[i + 1][2:]):
                if num(t) is not None and num(w) is not None:
                    curve.append((num(t), num(w)))

    visc = []
    for r in rows[cd:]:
        m = re.match(r"Viscosity at *(\d+)", txt(cell(r, 1)))
        if m and num(cell(r, 2)) is not None:
            visc.append((float(m.group(1)), num(cell(r, 2))))

    tan_row = row(r"^Acidity")
    sulfur = right(rows, r"^Sulphur \(%")
    whole = {
        "api": right(rows, r"^Gravity \(.API\)"),
        "sulfur": sulfur if sulfur is not None else num(cell(s, 2)),
        "tan": num(cell(tan_row, 2)),
        "country": txt(right_cell(rows, r"^Origin:?$")),
        "year": year_of(right_cell(rows, r"^Sample Date")),
    }
    return whole, curve, cuts, visc


def read_total(sh):
    rows = sh["Assay"] if "Assay" in sh else next(iter(sh.values()))
    props = find(rows, r"PROPERTIES OF TBP CUTS")
    top = props[0] if props else len(rows)

    # The curve sits in two column pairs headed "°C | wt%". Their position differs
    # between the older and newer templates, so locate them by the header.
    columns = set()
    for r in rows[:top]:
        for j in range(len(r) - 1):
            if txt(r[j]) == "°C" and txt(r[j + 1]).replace(" ", "").lower() == "wt%" and j > 6:
                if "vol" in txt(cell(r, j + 2)).lower():
                    columns.add(j)
    curve = []
    for r in rows[:top]:
        for j in columns:
            t, w = num(cell(r, j)), num(cell(r, j + 1))
            if t is not None and w is not None:
                curve.append((t, w))

    # cut table: label, then yield wt, yield vol, density kg/m3, sulfur wt%
    spans = []
    for r in rows[top:]:
        for j, c in enumerate(r):
            label = txt(c).replace(" ", "")
            if re.fullmatch(r"(C5|\d+)-\d+|>\d+", label):
                y, d, s = num(cell(r, j + 1)), num(cell(r, j + 3)), num(cell(r, j + 4))
                if y is not None and d is not None and s is not None:
                    if label.startswith(">"):
                        spans.append((float(label[1:]), None, (y, d / 1000, s)))
                    else:
                        a, b = label.split("-")
                        spans.append((5.0 if a == "C5" else float(a), float(b), (y, d / 1000, s)))
                break

    # longest chain of back-to-back cuts that ends in a residue
    best = []

    def walk(pos, path):
        nonlocal best
        for a, b, val in spans:
            if a == pos:
                if b is None:
                    if len(path) + 1 > len(best):
                        best = path + [val]
                else:
                    walk(b, path + [val])

    if spans:
        walk(min(a for a, _, _ in spans), [])

    # newer template: "Viscosity, cSt at | 10 °C | value", then "50 °C | value"
    # older template: "Viscosity, cSt at 10 °C | value"
    visc = []
    hit = find(rows, r"^Viscosity,? cSt")
    if hit:
        for r in rows[hit[0]:hit[0] + 3]:
            for j, c in enumerate(r[:4]):
                m = re.search(r"(\d+(?:[.,]\d+)?) *°C$", txt(c))
                if m:
                    value = next((num(v) for v in r[j + 1:j + 5] if txt(v)), None)
                    if value is not None:
                        visc.append((num(m.group(1)), value))
                    break

    country = right_cell(rows, r"^Country$")
    whole = {
        "api": right(rows, r"API$"),
        "sulfur": right(rows, r"^Sulphur,? wt"),
        "tan": right(rows, r"^Acidity,? mg"),
        "country": txt(country),
        "year": year_of(right_cell(rows, r"^Assay( Date)?$")),
    }
    return whole, curve, best, visc


READERS = {"equinor": read_equinor_exxon, "exxonmobil": read_equinor_exxon,
           "bp": read_bp, "totalenergies": read_total}


# ---------- putting everything on a common basis ----------

def yields_at_bounds(curve):
    """Cumulative wt% distilled at each common boundary."""
    points = {}
    for t, w in curve:
        points[t] = w
    t = np.array(sorted(points))
    w = np.maximum.accumulate(np.array([points[x] for x in t]))
    f = PchipInterpolator(t, np.clip(w, 0, 100))
    out = []
    for b in BOUNDS:
        if b <= t[-1]:
            if b < t[0]:
                raise ValueError(f"curve starts at {t[0]:.0f} C")
            out.append(float(f(b)))
        elif w[-1] >= 98:  # light crude that has all boiled off before this boundary
            out.append(float(w[-1]))
        else:
            raise ValueError(f"curve stops at {t[-1]:.0f} C with {w[-1]:.0f}% distilled")
    return out


def recut(cuts, cum_at_bounds):
    """Sulfur and density of the five common cuts, from the publisher's cuts."""
    cuts = [c for c in cuts if c[0] is not None]
    gas = max(0.0, 100 - sum(c[0] for c in cuts))
    if gas > 0.05:
        cuts = [(gas, GAS_DENSITY, 0.0)] + cuts
    filled = []
    for i, (y, d, s) in enumerate(cuts):
        # only the gas and trace cuts may be blank
        if (d is None or s is None) and not (i == 0 or y < 1.0):
            raise ValueError(f"a {y:.1f}% cut has no density or sulfur")
        if d is None:
            d = GAS_DENSITY if i == 0 else filled[-1][1]
        if s is None:
            s = 0.0 if i == 0 else filled[-1][2]
        filled.append((y, d, s))

    total = sum(y for y, _, _ in filled)
    x, sulfur_mass, volume = [0.0], [0.0], [0.0]
    for y, d, s in filled:
        if y <= 0:
            continue
        w = y * 100 / total
        x.append(x[-1] + w)
        sulfur_mass.append(sulfur_mass[-1] + w * s)
        volume.append(volume[-1] + w / d)
    f_s = PchipInterpolator(x, sulfur_mass)
    f_v = PchipInterpolator(x, volume)

    edges = [0.0] + [min(c, x[-1]) for c in cum_at_bounds] + [x[-1]]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        width = hi - lo
        if width < 0.5:  # too little material for its properties to mean anything
            out.append((max(width, 0.0), None, None))
        else:
            out.append((width, width / float(f_v(hi) - f_v(lo)), float(f_s(hi) - f_s(lo)) / width))
    return out


def viscosity_at_40(points):
    """cSt at 40 C from the two measurements closest to 40 C."""
    points = dict((t, v) for t, v in points if v and v > 0.31)
    if 40.0 in points:
        return points[40.0], "measured"
    if len(points) < 2:
        return None, "not available"
    below = sorted((t for t in points if t < 40), reverse=True)
    above = sorted(t for t in points if t > 40)
    if below and above:
        pair, how = (below[0], above[0]), "interpolated"
    else:
        pair, how = tuple(sorted(points, key=lambda t: abs(t - 40))[:2]), "extrapolated"
    x = [math.log10(t + 273.15) for t in pair]
    z = [math.log10(math.log10(points[t] + 0.7)) for t in pair]
    z40 = z[0] + (z[1] - z[0]) * (math.log10(313.15) - x[0]) / (x[1] - x[0])
    return 10 ** (10 ** z40) - 0.7, how


# Same crude under different names. All versions share a group so that a model
# is never tested on a crude it has seen in training.
ALIASES = {
    "aasgard": "asgard", "azeribtc": "azeri", "azerilight": "azeri", "azericeyhan": "azeri",
    "upperzakhum": "upperzakum", "saxibatuque": "saxi", "basrahheavy": "basrah",
    "basrahmedium": "basrah", "roncadorheavy": "roncador", "roncadorlight": "roncador",
    "fortiesbl": "forties", "omanexport": "oman", "alaskanorthslope": "ans",
}


def group_of(filename):
    s = os.path.splitext(filename)[0].lower()
    s = re.sub(r"(19|20)\d\d([- ]?\d\d)?", "", s)
    s = re.sub(r"blend|export|condensate|mix|v-2", "", s)
    s = re.sub(r"[^a-z]", "", s)
    return ALIASES.get(s, s)


def process(source, path):
    whole, curve, cuts, visc = READERS[source](sheets(path))
    cum = yields_at_bounds(curve)
    five = recut(cuts, cum)
    v40, how = viscosity_at_40(visc)
    density = 141.5 / (whole["api"] + 131.5) * 0.999016

    rec = {
        "crude": os.path.splitext(os.path.basename(path))[0],
        "group": group_of(os.path.basename(path)),
        "source": source,
        "country": whole["country"],
        "assay_year": whole["year"],
        "api": whole["api"],
        "sulfur_wt": whole["sulfur"],
        "visc40_cst": v40,
        "visc40_how": how,
        "tan_mgkoh_g": whole["tan"],
    }
    for name, (y, d, s) in zip(CUTS, five):
        rec[f"{name}_yield_wt"] = y
        rec[f"{name}_density"] = d
        rec[f"{name}_sulfur_wt"] = s

    # checks: do the five cuts rebuild the whole crude?
    s_cuts = sum(y * (s or 0) for y, _, s in five) / 100
    vol = sum(y / d for y, d, _ in five if d)
    d_cuts = sum(y for y, d, _ in five if d) / vol
    rec["check_sulfur_from_cuts"] = s_cuts
    rec["check_density_error_pct"] = 100 * (d_cuts - density) / density
    flags = []
    if whole["sulfur"] is not None and abs(s_cuts - whole["sulfur"]) > max(0.15 * whole["sulfur"], 0.05):
        flags.append("sulfur does not add up")
    if abs(rec["check_density_error_pct"]) > 2:
        flags.append("density does not add up")
    rec["flag"] = "; ".join(flags)
    return rec


def main(root):
    records, skipped = [], []
    for source in READERS:
        for f in sorted(os.listdir(os.path.join(root, source))):
            if f in EXCLUDE:
                skipped.append((source, f, EXCLUDE[f]))
                continue
            try:
                records.append(process(source, os.path.join(root, source, f)))
            except Exception as e:
                skipped.append((source, f, f"{type(e).__name__}: {e}"))

    out = os.path.join(root, "combined.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0]))
        w.writeheader()
        for r in records:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

    print(f"wrote {len(records)} assays, {len({r['group'] for r in records})} crude groups -> {out}")
    for s in skipped:
        print("skipped:", *s)


if __name__ == "__main__":
    main(sys.argv[1])
