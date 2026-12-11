"""Tube roughness presets and custom values."""

import json
from pathlib import Path

import pytest

from she.cli import parse_input
from she.hydraulics import ROUGHNESS_PRESETS_M
from she.rating import rate_exchanger

SAMPLE = json.loads((Path(__file__).resolve().parents[1] / "sample_input.json").read_text(encoding="utf-8"))


# 48 tubes in 4 passes keeps the tube flow turbulent; roughness has no effect in laminar flow.
TURBULENT = {**SAMPLE, "tube_passes": 4,
             "geometry": {**SAMPLE["geometry"], "tube_count": 48, "shell_inner_diameter_m": 0.22,
                          "baffle_spacing_m": 0.12}}


def rate(**extra):
    case, geometry, passes, constraints = parse_input({**TURBULENT, **extra})
    return case, rate_exchanger(case, geometry, passes, constraints)


def test_default_is_carbon_steel():
    case, _ = rate()
    assert case.tube_roughness_m == ROUGHNESS_PRESETS_M["carbon_steel"]


@pytest.mark.parametrize("name", ROUGHNESS_PRESETS_M)
def test_each_preset_is_applied(name):
    case, _ = rate(tube_roughness_preset=name)
    assert case.tube_roughness_m == ROUGHNESS_PRESETS_M[name]


def test_custom_value_changes_pressure_drop_only():
    _, smooth = rate(tube_roughness_m=0.0)
    _, rough = rate(tube_roughness_m=0.0005)
    assert rough.tube_pressure_drop_pa > smooth.tube_pressure_drop_pa
    assert rough.tube_h_w_m2_k == smooth.tube_h_w_m2_k


@pytest.mark.parametrize("extra, message", [
    ({"tube_roughness_preset": "wood"}, "tube_roughness_preset must be one of"),
    ({"tube_roughness_m": -1e-5}, "tube_roughness_m must be finite and non-negative"),
    ({"tube_roughness_m": "rough"}, "tube_roughness_m must be a number"),
    ({"tube_roughness_m": 1e-5, "tube_roughness_preset": "cast_iron"}, "not both"),
])
def test_bad_input_is_rejected(extra, message):
    with pytest.raises(ValueError, match=message):
        rate(**extra)


def test_web_page_offers_every_preset():
    page = (Path(__file__).resolve().parents[1] / "src" / "she" / "static" / "index.html").read_text(encoding="utf-8")
    for name in ROUGHNESS_PRESETS_M:
        assert f'["{name}",' in page
