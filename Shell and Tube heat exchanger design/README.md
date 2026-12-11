# Shell-and-Tube Heat Exchanger Design Tool

![Python](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-pytest-green)
![Status](https://img.shields.io/badge/status-preliminary%20design-orange)

A Python package for preliminary thermal, hydraulic and mechanical design of shell-and-tube heat exchangers. All calculations are in SI units. You can use it as a library, from the command line, or through a small local web interface.

> **Disclaimer:** This tool is for preliminary design and screening only. Final designs must be checked against the applicable TEMA Standards and reviewed by a qualified engineer.

---

## Features

- **Thermal design:** heat duty, LMTD, F-correction factor (1 shell pass, 2+ tube passes), tube-side and Kern shell-side coefficients, overall U, required area and tube count.
- **Bell–Delaware shell side:** ideal cross-flow coefficient with J-factor corrections (Jc, Jl, Jb, Js, Jr) and shell-side pressure-drop components.
- **Hydraulics:** tube-side pressure drop with Colebrook–White friction and Sieder–Tate viscosity correction.
- **Rating and design:** rates a given geometry, or searches tube count, passes, shell diameter and baffle spacing under pressure-drop and duty constraints.
- **Mechanical screening:** fixed tube-sheet thickness, TEMA baffle-spacing limits and vortex-shedding vibration screen.
- **Cost proxy:** a relative figure for comparing design options.
- **Reports:** plain-text and Excel (`.xlsx`) design reports.
- **Interfaces:** a JSON-driven CLI and a local web page that uses only the standard library.

## Project structure

```
.
├── src/she/                # Package source
│   ├── properties.py       # Fluid property container / temperature correlations
│   ├── thermal.py          # Duty, LMTD, F, h, U, area
│   ├── geometry.py         # Bundle / shell geometry
│   ├── bell_delaware.py    # Bell–Delaware shell-side method
│   ├── hydraulics.py       # Tube-side pressure drop
│   ├── rating.py           # Rating and iterative design solver
│   ├── arrangement.py      # Shells in series and parallel
│   ├── mechanical.py       # Tube sheet, baffles, vibration
│   ├── cost.py             # Cost proxy
│   ├── reporting.py        # Text and Excel reports
│   ├── cli.py              # Command-line interface
│   ├── webapp.py           # Local web server
│   └── static/index.html   # Web UI
├── examples/               # Worked scripts, phases 1–4
├── tests/                  # pytest suite
├── sample_input.json       # Example CLI / web input
├── requirements.txt        # Pinned dependencies
└── pytest.ini
```

## Installation

You need Python 3.12 (the version used for development).

```bash
python -m venv .venv
```

Activate the virtual environment:

| Shell              | Command                         |
|--------------------|---------------------------------|
| Linux / macOS      | `source .venv/bin/activate`     |
| Windows PowerShell | `.venv\Scripts\Activate.ps1`    |
| Windows cmd        | `.venv\Scripts\activate.bat`    |

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

The package uses a `src/` layout. When you run the CLI or the web app with `python -m`, put `src` on the Python path:

- Linux / macOS: `export PYTHONPATH=src`
- Windows PowerShell: `$env:PYTHONPATH="src"`

The example scripts and the tests find `src/` on their own, so they don't need this.

### Command line

```bash
python -m she.cli sample_input.json --text-report report.txt --excel-report report.xlsx
```

The input is a JSON file. See [`sample_input.json`](sample_input.json) for the full schema.

- Temperatures are in K, mass flows in kg/s, dimensions in m, pressures in Pa and duties in W.
- The hot duty (`m·cp·ΔT`), the cold duty and `target_duty_w` must agree within 2 %, or the input is rejected.
- `hot_stream_side` (`"shell"` or `"tube"`) says which side the hot stream is on.
- Unknown fields are treated as errors.
- `max_shells_in_series` and `max_shells_in_parallel` (optional, default `1`, up to `12`) let the design search split the duty between identical shells when one is not enough. It picks the fewest shells that work. Pressure-drop limits apply to the whole path, so series shells share them. The detailed results then describe one shell, with totals shown separately.
- `transitional_h_margin` (optional, default `0.2`) is the fraction taken off tube-side h when the tube flow is transitional (Re 2,300–10,000). Set it to `0` to turn it off.
- Tube roughness is optional. Pick a preset with `"tube_roughness_preset"`, or give your own value in metres with `"tube_roughness_m"` (not both). The web page has the same choice in a drop-down.

| Preset | Roughness |
|---|---|
| `carbon_steel` (default, also commercial steel) | 0.045 mm |
| `stainless_steel` | 0.015 mm |
| `drawn_tubing` (copper, brass) | 0.0015 mm |
| `galvanized_steel` | 0.15 mm |
| `cast_iron` | 0.26 mm |

### Web interface

```bash
python -m she.webapp --open          # optional: --port 8000
```

This starts a server on `http://127.0.0.1:8000/`, reachable only from your machine. The page offers:

- a form editor and a raw JSON editor
- one **Run** button that always finds the best design (tubes, passes, shell and baffles)
- a side-by-side check of your own exchanger, if you also fill in its shell ID, tube count and baffle spacing (otherwise leave them blank)
- pass/fail checks, warnings and a live energy-balance indicator
- Excel report download

### Online version (GitHub Pages)

The same page can run with no server: `web/build.py` packages it with [Pyodide](https://pyodide.org), so the Python code runs inside the visitor's browser and inputs never leave their computer. The first visit downloads Python, NumPy and SciPy, which takes a few seconds.

To publish it, set **Settings → Pages → Source** to **GitHub Actions** in the repository, then push. The workflow in `.github/workflows/pages.yml` builds and deploys it to <https://voidsyntax-dev.github.io/Chemical-Engineering-Projects/>.

To try the build locally:

```bash
python web/build.py                       # writes _site/
python -m http.server 8000 --directory _site
```

### Examples

Run the scripts from any directory:

```bash
python examples/phase1_basic_design.py       # Thermal fundamentals
python examples/phase2_bell_delaware.py      # Kern vs Bell–Delaware
python examples/phase3_rating_and_design.py  # Rating and design solver
python examples/phase4_full_workflow.py      # JSON input -> reports
```

### As a library

```python
from she import FluidProperties, BundleGeometry, RatingInput, DesignConstraints, solve_design

water   = FluidProperties(323, 980, 4180, 0.0008, 0.6)
process = FluidProperties(398, 850, 2400, 0.0012, 0.12)
case  = RatingInput(501_600, 423.15, 373.15, 293.15, 353.15, water, process, 2.0, 4.18, 5.0, 0.016)
trial = BundleGeometry(0.65, 0.01905, 0.0254, 240, baffle_spacing_m=0.2)

solution = solve_design(case, trial, 2, DesignConstraints(max_tube_pressure_drop_pa=200_000,
                                                         max_shell_pressure_drop_pa=100_000))
print(solution.geometry.tube_count, solution.rating.overall_u_w_m2_k)
```

## Testing

```bash
pytest
```

`pytest.ini` puts `src` on the path and collects tests from `tests/`.

## Validation against published examples

The correlations are compared with four worked examples covering three exchangers:

- **A.** Sinnott (Coulson & Richardson Vol. 6), Example 12.1: methanol cooled by water, Kern's method
- **B.** Sinnott, Example 12.4: the same exchanger by Bell's method, with 356 mm baffle spacing
- **C.** Sinnott, Example 12.3 (final design): kerosene heating crude oil, Kern's method
- **D.** Kern, *Process Heat Transfer*, Example 7.3, from a [third-party worked solution](https://ftransp.wordpress.com/wp-content/uploads/2013/07/ejercicio-7-3-kern.pdf): square tube pitch

| Quantity | Case | Published | This tool | Deviation |
|---|---|---:|---:|---:|
| F factor | A | 0.85 | 0.812 | −4.4 % |
| F factor | C | 0.88 | 0.876 | −0.4 % |
| F factor | D | 0.92 | 0.892 | −3.1 % |
| Tube-side h, W/m²K | A | 3812 | 3715 | −2.5 % |
| Tube-side h, W/m²K | C | 680 | 727 | +6.9 % |
| Tube-side h, W/m²K | D | 738 | 903 | +22.3 % |
| Shell-side h (Kern), W/m²K | A | 2740 | 2652 | −3.2 % |
| Shell-side h (Kern), W/m²K | C | 1177 | 1136 | −3.5 % |
| Shell-side h (Kern), W/m²K | D | 943 | 987 | +4.7 % |
| Overall U (Kern), W/m²K | A | 738 | 727 | −1.4 % |
| Overall U (Kern), W/m²K | C | 288 | 299 | +4.0 % |
| Clean overall U (Kern), W/m²K | D | 363 | 410 | +12.7 % |
| Ideal crossflow h, W/m²K | B | 2272 | 2208 | −2.8 % |
| Shell-side h (Bell–Delaware), W/m²K | B | 1246 | 1433 | +15.0 % |
| Shell-side pressure drop (Bell–Delaware), kPa | B | 8.05 | 7.15 | −11.2 % |
| Tube-side pressure drop, kPa | A | 7.2 | 7.5 | +3.7 % |
| Tube-side pressure drop, kPa | C | 66.0 | 62.0 | −6.1 % |

The Kern comparisons use `kern_shell_side_h`; rating and design in this tool use Bell–Delaware.

**Where it differs, and why**

- **Tube-side pressure drop** is within 7 %. It assumes carbon-steel roughness (0.045 mm) by default and 2.5 velocity heads of losses per tube pass, plus nozzle losses.
- **Bell–Delaware h is 15 % high.** Most of this is the leakage factor. Sinnott's shell-to-baffle leakage area is twice the one this tool calculates; using Sinnott's area brings h to 1296 W/m²K, 4 % above the book.
- **Tube-side h in case D is 22 % high.** The flow is transitional (Re ≈ 8,200), where the tool only interpolates between the laminar and turbulent values. For Re between 2,300 and 10,000, rating and design therefore reduce tube-side h by 20 % by default (see `transitional_h_margin` under Command line). The comparison above is of the raw correlation, without this margin.
- **F factors** differ slightly because the books read them from charts and the tool uses the exact equation.

Reproduce the comparison with `python examples/validation_published.py`. The test suite checks these values too.

## Limitations

- One shell pass per shell (the design search can combine shells in series and parallel; checking your own geometry covers a single shell). A single tube pass is treated as counter-current; otherwise the number of tube passes must be even.
- No phase change (no condensation or boiling).
- Bell–Delaware covers 30° and 90° tube layouts only.
- Tube-sheet thickness, vibration (vortex shedding only) and return/nozzle losses are rough screens.
- The cost value is only a proxy for comparing options.
