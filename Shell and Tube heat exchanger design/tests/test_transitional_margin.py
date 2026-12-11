"""Safety margin on tube-side h in transitional flow."""

import json
from pathlib import Path

import pytest

from she.cli import parse_input
from she.rating import rate_exchanger
from she.thermal import tube_flow_regime

SAMPLE = json.loads((Path(__file__).resolve().parents[1] / "sample_input.json").read_text(encoding="utf-8"))


def rate(tube_count, **extra):
    data = {**SAMPLE, "tube_passes": 4, **extra,
            "geometry": {**SAMPLE["geometry"], "tube_count": tube_count, "shell_inner_diameter_m": 0.65,
                         "baffle_spacing_m": 0.2}}
    case, geometry, passes, constraints = parse_input(data)
    return rate_exchanger(case, geometry, passes, constraints)


@pytest.mark.parametrize("tube_count, regime", [(48, "turbulent"), (120, "transitional"), (400, "laminar")])
def test_margin_applies_only_to_transitional_flow(tube_count, regime):
    with_margin, without = rate(tube_count), rate(tube_count, transitional_h_margin=0)
    assert tube_flow_regime(with_margin.tube_pressure.reynolds) == regime
    expected = 0.2 if regime == "transitional" else 0.0
    assert with_margin.tube_h_margin_applied == pytest.approx(expected)
    assert with_margin.tube_h_w_m2_k == pytest.approx(without.tube_h_w_m2_k * (1 - expected))
    assert with_margin.tube_pressure_drop_pa == without.tube_pressure_drop_pa


def test_custom_margin():
    assert rate(120, transitional_h_margin=0.1).tube_h_margin_applied == pytest.approx(0.1)


def test_h_never_drops_below_laminar_value():
    laminar_h = 3.66 * SAMPLE["cold_stream"]["conductivity_w_m_k"] / SAMPLE["tube_inner_diameter_m"]
    result = rate(120, transitional_h_margin=0.99)
    assert result.tube_h_w_m2_k == pytest.approx(laminar_h)


@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_out_of_range_margin_is_rejected(value):
    with pytest.raises(ValueError, match="transitional_h_margin"):
        rate(120, transitional_h_margin=value)
