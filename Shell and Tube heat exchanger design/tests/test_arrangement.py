"""Shells in series and parallel."""

import json
from pathlib import Path

import pytest

from she import single_shell_case, solve_arrangement, solve_design
from she.cli import main, parse_input
from she.webapp import run_design

SAMPLE = json.loads((Path(__file__).resolve().parents[1] / "sample_input.json").read_text(encoding="utf-8"))


def big_case(**extra):
    """The sample with eight times the flow and a small shell limit, so one shell cannot do it."""
    data = json.loads(json.dumps(SAMPLE))
    data["target_duty_w"] *= 8
    data["hot_stream"]["mass_flow_kg_s"] *= 8
    data["cold_stream"]["mass_flow_kg_s"] *= 8
    data["constraints"]["max_shell_diameter_m"] = 0.35
    return {**data, **extra}


def test_one_shell_leaves_the_case_unchanged():
    case = parse_input(SAMPLE)[0]
    assert single_shell_case(case, 1, 1) is case


@pytest.mark.parametrize("series", [2, 3, 5])
def test_identical_shells_in_series_reach_the_overall_outlets(series):
    case = parse_input(SAMPLE)[0]
    shell = single_shell_case(case, series, 1)
    c_hot = case.hot_mass_flow_kg_s * case.hot_fluid.specific_heat_j_kg_k
    c_cold = case.cold_mass_flow_kg_s * case.cold_fluid.specific_heat_j_kg_k
    c_min = min(c_hot, c_cold)
    effectiveness = shell.stream_duties_w[1] / (c_min * (shell.hot_inlet_k - shell.cold_inlet_k))
    # march from the hot end through identical shells
    hot, cold_out = case.hot_inlet_k, case.cold_outlet_k
    for _ in range(series):
        q = effectiveness * c_min * (hot - cold_out) / (1 - effectiveness * c_min / c_cold)
        hot, cold_out = hot - q / c_hot, cold_out - q / c_cold
    assert cold_out == pytest.approx(case.cold_inlet_k, abs=0.01)
    assert hot == pytest.approx(case.hot_outlet_k, rel=1e-3)


def test_parallel_splits_flow_and_duty():
    case = parse_input(SAMPLE)[0]
    shell = single_shell_case(case, 1, 4)
    assert shell.tube_mass_flow_kg_s == pytest.approx(case.tube_mass_flow_kg_s / 4)
    assert shell.shell_mass_flow_kg_s == pytest.approx(case.shell_mass_flow_kg_s / 4)
    assert shell.target_duty_w == pytest.approx(case.target_duty_w / 4)
    assert shell.hot_outlet_k == pytest.approx(case.hot_outlet_k)


def test_uses_one_shell_when_one_is_enough():
    case, geometry, passes, constraints = parse_input(SAMPLE)
    found = solve_arrangement(case, geometry, passes, constraints, 3, 3)
    assert found.shells == 1
    assert found.solution.geometry == solve_design(case, geometry, passes, constraints).geometry


def test_adds_shells_when_one_is_not_enough():
    case, geometry, passes, constraints = parse_input(big_case())
    with pytest.raises(RuntimeError):
        solve_design(case, geometry, passes, constraints)
    found = solve_arrangement(case, geometry, passes, constraints, 4, 4)
    assert found.shells > 1
    assert found.solution.rating.feasible
    assert found.total_tube_pressure_drop_pa <= constraints.max_tube_pressure_drop_pa
    assert found.total_shell_pressure_drop_pa <= constraints.max_shell_pressure_drop_pa


def test_web_and_command_line_report_the_arrangement(tmp_path):
    data = big_case(max_shells_in_series=4, max_shells_in_parallel=4)
    arrangement = run_design(data)["arrangement"]
    assert arrangement["shells"] == arrangement["series"] * arrangement["parallel"] > 1
    path = tmp_path / "in.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    text = tmp_path / "r.txt"
    assert main([str(path), "--text-report", str(text), "--excel-report", str(tmp_path / "r.xlsx")]) == 0
    assert "[SHELL ARRANGEMENT]" in text.read_text(encoding="utf-8")


@pytest.mark.parametrize("value", [0, 13, 1.5])
def test_bad_shell_limit_is_rejected(value):
    with pytest.raises(ValueError, match="max_shells_in_series"):
        run_design({**SAMPLE, "max_shells_in_series": value})
