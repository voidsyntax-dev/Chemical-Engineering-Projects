"""One run that designs, and also rates the user's geometry when it is given."""

import json
from pathlib import Path

import pytest

from she.webapp import build_report, run_combined, run_design

SAMPLE = json.loads((Path(__file__).resolve().parents[1] / "sample_input.json").read_text(encoding="utf-8"))
OWN = ("shell_inner_diameter_m", "tube_count", "baffle_spacing_m")


def without(*keys):
    return {**SAMPLE, "geometry": {k: v for k, v in SAMPLE["geometry"].items() if k not in keys}}


def test_full_geometry_gives_design_and_rating():
    out = run_combined(SAMPLE)
    assert out["design"]["feasible"]
    assert out["rating"]["geometry"]["tube_count"] == SAMPLE["geometry"]["tube_count"]
    assert out["note"] is None


def test_blank_geometry_gives_the_same_design_and_no_rating():
    out = run_combined(without(*OWN))
    assert out["rating"] is None and out["note"] is None
    assert out["design"]["geometry"] == run_design(SAMPLE)["geometry"]


def test_partial_geometry_explains_what_is_missing():
    out = run_combined(without("tube_count"))
    assert out["design"] and out["rating"] is None
    assert "all three" in out["note"]


def test_impossible_own_geometry_still_returns_the_design():
    data = {**SAMPLE, "geometry": {**SAMPLE["geometry"], "tube_count": 5000}}
    out = run_combined(data)
    assert out["design"]["feasible"]
    assert out["rating"] is None and out["rating_error"]


def test_bad_input_is_still_rejected():
    with pytest.raises(ValueError):
        run_combined({**SAMPLE, "tube_length_m": "long"})


def test_report_works_with_blank_geometry():
    assert build_report(without(*OWN))[:2] == b"PK"
