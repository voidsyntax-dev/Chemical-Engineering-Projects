"""Compare the tool with published worked examples.

Sources
  A. Sinnott, Coulson & Richardson's Chemical Engineering Vol. 6, Example 12.1
     (methanol / brackish water, Kern's method).
  B. Same book, Example 12.4 (the same exchanger by Bell's method, 356 mm baffle pitch).
  C. Same book, Example 12.3, final design (kerosene / crude oil, Kern's method).
  D. Kern, Process Heat Transfer, Example 7.3 (kerosene / crude oil, square pitch),
     taken from a third-party worked solution converted from US units.

Published values are typed in as printed.  Run: python examples/validation_published.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from she import BundleGeometry, FluidProperties
from she.bell_delaware import bell_delaware_shell_side
from she.hydraulics import tube_side_pressure_drop
from she.thermal import (
    correction_factor_1_2plus,
    kern_shell_side_h,
    lmtd_counterflow,
    overall_u,
    tube_side_h,
)

BTU_H = 5.678263  # Btu/(h ft2 F) -> W/(m2 K)


def f_factor(hot_in, hot_out, cold_in, cold_out):
    p = (cold_out - cold_in) / (hot_in - cold_in)
    r = (hot_in - hot_out) / (cold_out - cold_in)
    return correction_factor_1_2plus(p, r)


def kern_h(flow, fluid, geometry):
    return kern_shell_side_h(
        flow, fluid.density_kg_m3, fluid.viscosity_pa_s, fluid.conductivity_w_m_k,
        fluid.specific_heat_j_kg_k, geometry.shell_inner_diameter_m,
        geometry.tube_outer_diameter_m, geometry.tube_pitch_m,
        geometry.baffle_spacing_m, geometry.tube_layout,
    )


def tube_h(flow, fluid, inner_d, count, passes):
    return tube_side_h(
        flow, fluid.density_kg_m3, fluid.viscosity_pa_s, fluid.conductivity_w_m_k,
        fluid.specific_heat_j_kg_k, inner_d, count, passes, heating=True,
    )


# --- A and B: Sinnott Examples 12.1 and 12.4 ---------------------------------
# FluidProperties(temperature K, density, cp, viscosity, conductivity)
methanol = FluidProperties(340.65, 750, 2840, 0.00034, 0.19)
water = FluidProperties(305.65, 995, 4200, 0.0008, 0.59)
M_METHANOL, M_WATER = 100_000 / 3600, 68.9


def sinnott_methanol():
    # Kern case: 178 mm baffle spacing.
    geometry = BundleGeometry(0.894, 0.020, 0.025, 918, baffle_spacing_m=0.178)
    hi = tube_h(M_WATER, water, 0.016, 918, 2)
    ho = kern_h(M_METHANOL, methanol, geometry)
    u = overall_u(hi, ho, 0.016, 0.020, 50, 1 / 3000, 1 / 5000)
    dp = tube_side_pressure_drop(M_WATER, 995, 0.0008, 4.83, 0.016, 918, 2).total_pa
    return [
        ("LMTD, K", 31.0, lmtd_counterflow(368.15, 313.15, 298.15, 313.15)),
        ("F factor", 0.85, f_factor(95, 40, 25, 40)),
        ("Tube-side h, W/m2K", 3812, hi),
        ("Shell-side h (Kern), W/m2K", 2740, ho),
        ("Overall U (Kern), W/m2K", 738, u),
        ("Tube-side pressure drop, kPa", 7.2, dp / 1000),
    ]


def sinnott_bell():
    geometry = BundleGeometry(
        0.894, 0.020, 0.025, 918, baffle_spacing_m=0.356,
        tube_to_baffle_clearance_m=0.0008, shell_to_baffle_clearance_m=0.0048,
        seal_strips=4,  # one per five of the 20 crossflow rows
    )
    r = bell_delaware_shell_side(M_METHANOL, methanol, geometry, number_of_baffles=12)
    j = r.factors
    return [
        ("Ideal crossflow h, W/m2K", 2272, r.ideal_h_w_m2_k),
        # Sinnott's Fn (tube rows) has no separate factor in the Taborek method.
        ("Window factor (Fw / Jc)", 1.02, j["Jc"]),
        ("Bypass factor (Fb / Jb)", 0.87, j["Jb"]),
        ("Leakage factor (FL / Jl)", 0.60, j["Jl"]),
        ("Shell-side h, W/m2K", 1246, r.corrected_h_w_m2_k),
        ("Shell-side pressure drop, kPa", 8.05, r.pressure_drop_pa / 1000),
    ]


# --- C: Sinnott Example 12.3, final design -----------------------------------
def sinnott_kerosene():
    kerosene = FluidProperties(418.15, 730, 2470, 0.00043, 0.132)
    crude = FluidProperties(332.15, 820, 2050, 0.0032, 0.134)
    m_shell, m_tube = 20_000 / 3600, 70_000 / 3600
    geometry = BundleGeometry(0.596, 0.01905, 0.02381, 360, baffle_spacing_m=0.140)
    hi = tube_h(m_tube, crude, 0.01483, 360, 4)
    ho = kern_h(m_shell, kerosene, geometry)
    u = overall_u(hi, ho, 0.01483, 0.01905, 55, 0.00035, 0.0002)
    dp = tube_side_pressure_drop(m_tube, 820, 0.0032, 5.0, 0.01483, 360, 4).total_pa
    return [
        ("LMTD, K", 80.7, lmtd_counterflow(473.15, 363.15, 313.15, 351.15)),
        ("F factor", 0.88, f_factor(200, 90, 40, 78)),
        ("Tube-side h, W/m2K", 680, hi),
        ("Shell-side h (Kern), W/m2K", 1177, ho),
        ("Overall U (Kern), W/m2K", 288, u),
        ("Tube-side pressure drop, kPa", 66.0, dp / 1000),
    ]


# --- D: Kern Example 7.3 -----------------------------------------------------
def kern_7_3():
    # Densities are not given and do not affect h; typical values are used.
    kerosene = FluidProperties(419.26, 730, 2533, 0.0004, 0.1324)
    crude = FluidProperties(330.37, 820, 2051.5, 0.0036, 0.13327)
    m_shell, m_tube = 43_800 * 0.45359237 / 3600, 149_000 * 0.45359237 / 3600
    geometry = BundleGeometry(0.53975, 0.0254, 0.03175, 158, baffle_spacing_m=0.127,
                              tube_layout="square")
    # 158 tubes in 4 passes is 39.5 per pass; doubling flow over 2 passes is equivalent.
    hi = tube_h(2 * m_tube, crude, 0.020574, 158, 2)
    ho = kern_h(m_shell, kerosene, geometry)
    u = overall_u(hi, ho, 0.020574, 0.0254, 45)  # clean; wall conductivity assumed
    return [
        ("LMTD, K", 152.2 / 1.8, lmtd_counterflow(390, 200, 100, 170) / 1.8),
        ("F factor", 0.92, f_factor(390, 200, 100, 170)),
        ("Tube-side h, W/m2K", 130 * BTU_H, hi),
        ("Shell-side h (Kern), W/m2K", 166 * BTU_H, ho),
        ("Clean overall U, W/m2K", 64 * BTU_H, u),
    ]


CASES = {
    "A. Sinnott 12.1: methanol / water": sinnott_methanol,
    "B. Sinnott 12.4: Bell's method": sinnott_bell,
    "C. Sinnott 12.3: kerosene / crude": sinnott_kerosene,
    "D. Kern 7.3: kerosene / crude": kern_7_3,
}


def deviation_percent(published, calculated):
    return 100 * (calculated - published) / published


if __name__ == "__main__":
    for title, case in CASES.items():
        print(f"\n{title}")
        print(f"{'Quantity':34}{'Published':>11}{'This tool':>11}{'Deviation':>11}")
        for name, published, calculated in case():
            print(f"{name:34}{published:11.4g}{calculated:11.4g}"
                  f"{deviation_percent(published, calculated):+10.1f}%")
