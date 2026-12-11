# Which Crudes Need a Full Assay?

A refinery choosing between crude cargoes needs to know what each one will turn into in the crude and vacuum distillation units. That takes a full crude assay, which is slow, and the library assay on file may be years old. Four tests can be run on a fresh sample quickly:

| Test | Method |
|---|---|
| API gravity (density) | ASTM D5002 |
| Total sulfur | ASTM D4294 |
| Kinematic viscosity at 40 °C | ASTM D445 |
| Total acid number (TAN) | ASTM D664 |

This project estimates the five-cut assay (naphtha through residue) from those four tests, learning from 182 published assays across 126 crudes. It then uses a refinery linear program (LP) to value each crude, and asks:

> **When is the remaining uncertainty big enough to make you buy the wrong crude, and what is worth testing to avoid it?**

*Tools: Python, scikit-learn, conformal prediction, refinery LP for crude valuation.*

## What it found

A buyer is offered five crudes and picks one. Tested on crudes the model had never seen, at 2025 product prices:

| How the buyer estimates each crude | Picks the best one | Value lost per barrel | Lost per 2-million-barrel cargo |
|---|---|---|---|
| No estimate (takes the biggest discount) | 40% | $1.30 | $2.6 M |
| Correlation on API gravity alone | 54% | $0.80 | $1.6 M |
| Closest known crudes | 71% | $0.34 | $0.7 M |
| **Four tests, machine-learning model** | **74%** | **$0.27** | **$0.5 M** |
| Four tests + simulated distillation (ASTM D7169)* | 88% | $0.05 | $0.1 M |

\* Estimated: the distillation readings are taken from the published assays with an assumed 1 wt% error, not from real D7169 runs.

![Cost of buying the wrong crude](figures/3_cost_of_wrong_choice.png)

1. **The purchase flips when the two best crudes are close in value.** Within $0.25/bbl of each other, the pick is wrong about half the time. More than $3/bbl apart, only 6% of the time.
2. **The model knows when it is unsure.** When it says it is 76% sure, it is right about 83% of the time.
3. **So you know which cargoes to assay in full.** Sending the 30% of decisions it is least sure about removes about 60% of the losses. Picking 30% at random removes about 30%.
4. **Distillation yields are what matter.** With exact yields the loss would fall from $0.27 to $0.03. Exact cut sulfur would not help (in this refinery model). That is why one distillation run is worth so much.
5. **Lab error in the four tests barely matters.** Adding between-laboratory scatter to all of them moves the loss by about one cent. The limit is what four numbers can tell you, not how well they are measured.
6. **Simple statistics get most of the way.** A plain quadratic regression on the four tests loses $0.30 against the model's $0.26 (stress-test run). The big step is going from one test to four.

![How often the purchase flips](figures/4_flips_by_gap.png)

## The model refinery

| Cut | Boiling range (°C) | Where it can go |
|---|---|---|
| Naphtha (with gases) | below 150 | sold, blended into gasoline, or reformer |
| Kerosene | 150–230 | jet fuel, hydrotreated if needed |
| Diesel | 230–350 | hydrotreater, or high-sulfur gasoil |
| Vacuum gas oil (VGO) | 350–550 | fluid catalytic cracker (FCC) or hydrocracker |
| Vacuum residue | above 550 | coker or fuel oil |

The LP chooses every route to maximise margin, subject to unit capacities, a 91 octane minimum on gasoline, sulfur limits on jet and fuel oil, a sulfur plant, and a hydrogen balance (made by the reformer, used by the hydrotreater and hydrocracker, bought if short).

## How far to trust the dollar figures

This is a small model, not a planning LP like the ones refineries run. It processes one crude at a time, and its unit yields, octane numbers, capacities and costs are assumptions. Read the dollars as comparisons between methods, not as any real refinery's profit.

Prices for gasoline, jet, diesel and propane are [2025 US spot averages](https://www.eia.gov/dnav/pet/pet_pri_spt_s1_a.htm); other products are scaled with diesel. A different set of assumed prices gives the same picture: the model picks the best crude 73% of the time against 51% for API gravity alone.

## What is and is not new

Estimating assays from lab measurements is established practice, and commercial assay libraries do it. The contribution here is measuring the estimate by the **purchase decision** it leads to, and using that to decide which extra test or full assay is worth ordering.

The full write-up, including what was tried to break these results, is in [REPORT.md](REPORT.md).

## Try it

```
pip install -r requirements.txt
python src/predict.py --api 31.5 --sulfur 1.8 --visc40 9.5 --tan 0.15
```

With simulated distillation results (wt% boiled off by 150, 350 and 550 °C):

```
python src/predict.py --api 31.5 --sulfur 1.8 --visc40 9.5 --tan 0.15 --d150 15 --d350 48 --d550 78
```

`predict.py` needs `combined.csv`, which you build from the assay spreadsheets (next section).

## Getting the data

182 assays of 126 crudes, published by four companies. They are **not included here**; download them from the publishers and check their terms of use.

| Folder name | Publisher page | Files used |
|---|---|---|
| `equinor` | https://www.equinor.com/energy/crude-oil-assays | 46 |
| `exxonmobil` | https://corporate.exxonmobil.com/what-we-do/energy-supply/crude-trading/crude-oil-assays | 43 |
| `bp` | https://www.bp.com/en/global/bp-supply-trading-and-shipping/documents-and-downloads/technical-downloads/crudes-assays.html | 36 |
| `totalenergies` | https://trading.totalenergies.com/en/business-customers/oil/crude-assays/ (Source: TotalEnergies) | 58 |

Put the four folders inside a folder called `crude-assays` next to this one, then:

```
python src/run_all.py
```

This runs every step from the raw spreadsheets to the figures. Expect about an hour, mostly solving the refinery model over a million times.

## What is where

| Folder | Contents |
|---|---|
| `src/` | All the code |
| `tests/` | Sanity checks (`python tests/test_project.py`) |
| `results/` | Tables of every result |
| `figures/` | Charts |

The files in `src/`:

| File | Job |
|---|---|
| `build_table.py` | Reads four different spreadsheet layouts and puts every assay on the same five cuts |
| `common.py` | Shared loading, inputs, and the train/test split that keeps versions of a crude together |
| `models.py` | The predictors, from a one-variable correlation up to a model ensemble |
| `evaluate.py` | Compares them by cross-validation |
| `uncertainty.py` | Calibrated error bars (conformal prediction) |
| `distillation.py` | The optional fifth test |
| `refinery.py` | Linear program: what is a crude worth to a refinery? |
| `decision.py` | The buying simulation |
| `robustness.py` | Stress tests |
| `labtests.py`, `measurement.py` | Between-laboratory error of the four tests, and its effect |
| `price_check.py` | The buying simulation with a different set of prices |
| `buying.py` | Shorter buying simulation used by the last two checks |
| `figures.py` | Charts |
| `predict.py` | Estimate one assay |
| `run_all.py` | Runs every step in order |
