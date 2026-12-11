"""Hold the tool to its documented agreement with published worked examples.

The limits are the largest deviation (%) accepted for each quantity.  Wider
limits belong to the known method differences explained in the README.
"""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from validation_published import CASES, deviation_percent

DEFAULT_LIMIT = 5.0
KNOWN_GAPS = {
    # (case letter, quantity): limit, %
    ("B", "Leakage factor (FL / Jl)"): 18.0,
    ("B", "Shell-side h, W/m2K"): 16.0,
    ("B", "Shell-side pressure drop, kPa"): 12.0,
    ("C", "Tube-side h, W/m2K"): 8.0,
    ("C", "Tube-side pressure drop, kPa"): 7.0,
    ("D", "Tube-side h, W/m2K"): 24.0,
    ("D", "Clean overall U, W/m2K"): 14.0,
}

ROWS = [
    (title[0], name, published, calculated)
    for title, case in CASES.items()
    for name, published, calculated in case()
]


@pytest.mark.parametrize("case, name, published, calculated", ROWS,
                         ids=[f"{c}-{n}" for c, n, _, _ in ROWS])
def test_matches_published_value(case, name, published, calculated):
    limit = KNOWN_GAPS.get((case, name), DEFAULT_LIMIT)
    assert abs(deviation_percent(published, calculated)) <= limit
