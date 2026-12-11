"""Split a duty between identical shells in series and parallel."""

from dataclasses import dataclass, replace

from .geometry import BundleGeometry
from .rating import DesignConstraints, DesignSolution, RatingInput, solve_design


@dataclass(frozen=True)
class ShellArrangement:
    """``parallel`` identical branches, each with ``series`` identical shells.

    ``solution``, ``shell_case`` and ``shell_limits`` describe ONE shell (the
    one at the hot end).  Pressure drops add up along a branch.
    """

    series: int
    parallel: int
    solution: DesignSolution
    shell_case: RatingInput
    shell_limits: DesignConstraints

    @property
    def shells(self) -> int:
        return self.series * self.parallel

    @property
    def total_area_m2(self) -> float:
        return self.shells * self.solution.rating.area_m2

    @property
    def total_tube_pressure_drop_pa(self) -> float:
        return self.series * self.solution.rating.tube_pressure_drop_pa

    @property
    def total_shell_pressure_drop_pa(self) -> float:
        return self.series * self.solution.rating.shell_pressure_drop_pa


def single_shell_case(case: RatingInput, series: int, parallel: int) -> RatingInput:
    """The duty of the hot-end shell when ``case`` is shared between identical shells.

    Parallel branches split both flows equally.  Series shells are connected
    counter-currently and, being identical, share one effectiveness ``e1``,
    found from the overall effectiveness ``e`` and capacity ratio ``Cr``::

        x = ((1 - e Cr) / (1 - e)) ** (1 / series),   e1 = (x - 1) / (x - Cr)

    (``e1 = e / (series - e (series - 1))`` when ``Cr = 1``).  Identical shells
    do not carry equal duties unless ``Cr = 1``.
    """
    if series < 1 or parallel < 1:
        raise ValueError("series and parallel shell counts must be at least 1")
    if series == 1 and parallel == 1:
        return case
    hot_change = case.hot_inlet_k - case.hot_outlet_k
    cold_change = case.cold_outlet_k - case.cold_inlet_k
    duty = case.stream_duties_w[1]
    c_hot = case.hot_mass_flow_kg_s * case.hot_fluid.specific_heat_j_kg_k
    c_cold = case.cold_mass_flow_kg_s * case.cold_fluid.specific_heat_j_kg_k
    c_min = min(c_hot, c_cold)
    ratio = c_min / max(c_hot, c_cold)
    overall = duty / (c_min * (case.hot_inlet_k - case.cold_inlet_k))
    if overall >= 1:
        raise ValueError("the specified duty exceeds what any exchanger can transfer between these streams")
    if abs(1 - ratio) < 1e-9:
        each = overall / (series - overall * (series - 1))
    else:
        x = ((1 - overall * ratio) / (1 - overall)) ** (1 / series)
        each = (x - 1) / (x - ratio)
    first_duty = each * c_min * (case.hot_inlet_k - case.cold_outlet_k) / (1 - each * c_min / c_cold)
    fraction = 1.0 if series == 1 else first_duty / duty
    return replace(
        case,
        target_duty_w=case.target_duty_w * fraction / parallel,
        hot_outlet_k=case.hot_inlet_k - fraction * hot_change,
        cold_inlet_k=case.cold_outlet_k - fraction * cold_change,
        tube_mass_flow_kg_s=case.tube_mass_flow_kg_s / parallel,
        shell_mass_flow_kg_s=case.shell_mass_flow_kg_s / parallel,
    )


def solve_arrangement(
    case: RatingInput,
    initial_geometry: BundleGeometry,
    tube_passes: int = 2,
    constraints: DesignConstraints | None = None,
    max_series: int = 1,
    max_parallel: int = 1,
) -> ShellArrangement:
    """Find the design with the fewest shells, up to ``max_series`` x ``max_parallel``.

    Among arrangements with the same number of shells the smallest total area
    wins.  The pressure-drop limits apply to each stream's whole path, so each
    of ``n`` series shells gets ``1/n`` of them.  With both maxima at 1 this is
    the same as :func:`she.rating.solve_design`.
    """
    if max_series < 1 or max_parallel < 1:
        raise ValueError("max_series and max_parallel must be at least 1")
    constraints = constraints or DesignConstraints()
    if max_series == 1 and max_parallel == 1:
        return ShellArrangement(1, 1, solve_design(case, initial_geometry, tube_passes, constraints), case, constraints)
    options = [(s, p) for s in range(1, max_series + 1) for p in range(1, max_parallel + 1)]
    last_error = ""
    for count in sorted({s * p for s, p in options}):
        found = []
        for series, parallel in (o for o in options if o[0] * o[1] == count):
            limits = replace(
                constraints,
                max_tube_pressure_drop_pa=constraints.max_tube_pressure_drop_pa / series,
                max_shell_pressure_drop_pa=constraints.max_shell_pressure_drop_pa / series,
            )
            try:
                shell_case = single_shell_case(case, series, parallel)
                solution = solve_design(shell_case, initial_geometry, tube_passes, limits)
            except (RuntimeError, ValueError) as exc:
                last_error = str(exc)
                continue
            found.append(ShellArrangement(series, parallel, solution, shell_case, limits))
        if found:
            return min(found, key=lambda a: a.total_area_m2)
    raise RuntimeError(
        f"no feasible design with up to {max_series} shell(s) in series and {max_parallel} in parallel; "
        f"allow more shells or relax the limits (last attempt: {last_error})"
    )
