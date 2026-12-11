"""How much the four quick tests disagree between laboratories.

ASTM quotes "reproducibility" R: two labs testing the same sample differ by more
than R only 1 time in 20. The matching standard deviation of one result is
R / 2.77.

    Test        Method       Reproducibility used here          How solid
    API gravity ASTM D5002   0.00412 x density                  from the standard (2013 edition)
    Sulfur      ASTM D4294   1.9182 x S^0.6446, S in mg/kg      from the standard (2008 edition)
    Viscosity   ASTM D445    7.4% of the reading                secondary source, residual-fuel figure;
                                                                no crude oil figure found
    TAN         ASTM D664    44% of the reading                 secondary source, used-oil figure;
                                                                no crude oil figure found

For the last two the larger published figure is used, so the effect of lab error
is more likely overstated than understated.
"""
import numpy as np

R_TO_SD = 1 / 2.77
VISC_R = 0.074
TAN_R = 0.44


def density_from_api(api):
    return 141.5 / (api + 131.5) * 0.999016   # g/mL


def standard_deviations(api, sulfur_wt, visc40_cst, tan):
    """One standard deviation for each test, in density, wt%, cSt and mg KOH/g."""
    return (
        R_TO_SD * 0.00412 * density_from_api(api),
        R_TO_SD * 1.9182 * (sulfur_wt * 1e4) ** 0.6446 / 1e4,
        R_TO_SD * VISC_R * visc40_cst,
        R_TO_SD * TAN_R * tan,
    )


def remeasure(df, rng):
    """The same crudes as a different lab might have reported them."""
    api, s, v, tan = (df[c].to_numpy(float) for c in ("api", "sulfur_wt", "visc40_cst", "tan_mgkoh_g"))
    sd_density, sd_s, sd_v, sd_tan = standard_deviations(api, s, v, tan)
    n = len(df)
    density = density_from_api(api) + rng.normal(0, 1, n) * sd_density
    out = df.copy()
    out["api"] = 141.5 / (density / 0.999016) - 131.5
    out["sulfur_wt"] = np.clip(s + rng.normal(0, 1, n) * sd_s, 0, None)
    out["visc40_cst"] = np.clip(v + rng.normal(0, 1, n) * sd_v, 0.3 * v, None)
    out["tan_mgkoh_g"] = np.clip(tan + rng.normal(0, 1, n) * sd_tan, 0, None)
    return out
