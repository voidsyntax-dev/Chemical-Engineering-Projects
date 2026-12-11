# Crude and Vacuum Refinery with Heat Integration (DWSIM)

A steady-state model of a 100,000 barrel-per-day crude and vacuum distillation complex in DWSIM 10, based on a HYSYS CDU
flowsheet and built entirely by Python scripts.

Heating crude to distillation temperature is one of the largest fuel uses in a refinery. This project designs the heat exchanger
network that recovers that heat from the hot products, then asks the questions a plant would ask next: can the exchangers
actually be built, what do they pay back, and what happens when the refinery buys a different crude?

## Key results

| | |
|---|---:|
| Heat recovered | 107 MW in 18 exchangers (90 % of the pinch target) |
| Crude heater duty | 150 MW → 45 MW (70 % less) |
| Product cooling duty | 82.5 MW → 11.0 MW |
| Exchanger area, hydraulically feasible design | 12,748 m² in 76 shells (17 exchangers) |
| Net saving | US$17.7 million per year |
| Installed cost / simple payback | US$22.4 million / 1.3 years |
| CO₂ avoided | 200,000 t per year |

Savings are against the same plant with **no** heat recovery. A real refinery already recovers much of this heat, so a retrofit
would save far less.

## Process

```
Crude ─► Preheat 1 ─► Desalter ─► Preheat 2 ─► Fired heater ─► Pre-fractionator
                                                                  │
      ┌───────────────────────────────────────────────────────────┘
      ▼
   Preheat 3 ─► Atmospheric furnace ─► Atmospheric unit ─► Vacuum furnace ─► Vacuum unit

Overheads ─► Gas plant ─► Sweetening          Acid gas ─► Claus sulphur recovery
```

| Basis | |
|---|---|
| Crude | Arab-Heavy type, 589,000 kg/h, 27.6 °API, 2.85 wt% sulphur, about 11 PTB salt |
| Components | 19 real compounds and 11 pseudo-components (`build_scripts/assay.py`) |
| Thermodynamics | Peng-Robinson, Nested Loops v2 flash |
| Desalter | Removes 97.8 % of water and 95 % of salt; wash water 4.5 wt% of crude |
| Atmospheric unit | Flash zone 356 °C, 2.2 bar, 8,000 kg/h stripping steam |
| Vacuum unit | Flash at 0.08 bar |
| Gas plant | Two debutanisers, deethaniser, depropaniser, amine treating |
| Sulphur | Mercaptan oxidation of naphtha and LPG; Claus unit with three catalytic stages and tail-gas incinerator |

### Modelling choices
- **Crude and vacuum towers are cut-point splitters** with set draw temperatures and pumparound duties. DWSIM's rigorous column
  solvers would not converge on this wide-boiling feed.
- **The four light-end columns are rigorous** (12 to 24 stages, 14 to 32 bar).
- **Flash algorithm changed:** DWSIM's default flash returned false all-vapour results above about 250 °C for this crude.
  Nested Loops v2 fixed it.
- **Recycle blocks** close streams that DWSIM cannot order in a flowsheet this large.

## Products

| Product | kg/h | wt% of crude | Sulphur, wt% |
|---|---:|---:|---:|
| Naphtha (sweetened) | 41,629 | 7.1 | 0.15 |
| Kerosene | 96,828 | 16.4 | 0.49 |
| Diesel | 77,876 | 13.2 | 1.21 |
| Atmospheric gas oil | 25,575 | 4.3 | 2.23 |
| Light vacuum gas oil | 74,331 | 12.6 | 2.58 |
| Heavy vacuum gas oil | 75,410 | 12.8 | 3.56 |
| Vacuum residue | 189,304 | 32.1 | 5.31 |
| Propane, C4 LPG, fuel gas export | 4,803 | 0.8 | - |

Mass and sulphur balances close. Most sulphur stays in the heavy products because hydrotreating is outside the scope.

## 1. Heat integration

Pinch analysis at a 15 K minimum approach gives a minimum hot utility of 27.6 MW, or at most 119.3 MW of recovery. The network
achieves 107.2 MW on three crude preheat trains.

| Heater | No heat recovery | Integrated |
|---|---:|---:|
| Preheat before desalter | 42.8 MW | 0.1 MW |
| Heater after desalter | 27.4 MW | removed |
| Fired heater | 21.4 MW | 5.5 MW |
| Atmospheric furnace | 58.7 MW | 39.3 MW |
| **Total** | **150.3 MW** | **44.8 MW** |

The vacuum furnace (14.7 MW) is unchanged.

## 2. Exchanger design

Each exchanger was designed with the [shell-and-tube tool](<../Shell and Tube heat exchanger design>) in this repository
(Bell-Delaware shell side), using duties, temperatures and flows from the DWSIM model.

**A single crude path does not work hydraulically:** the crude loses more pressure than the pumps supply. Splitting it into two
parallel paths fixes this. Slower flow transfers heat less well, so more area is needed.

| Crude-side pressure drop | Single path | Two paths | Available |
|---|---:|---:|---:|
| Before desalter | 16.3 bar | 2.8 bar | 4.0 bar |
| Desalted crude | 19.2 bar | 3.0 bar | 5.5 bar |
| Stabilised crude | 4.2 bar | 1.5 bar | 3.5 bar |
| Total area / shells | 9,129 m² / 65 | 12,748 m² / 76 | |

### Two-path design

| No. | Hot stream | Train | Duty, MW | Shells (series × parallel) | Area, m² |
|---|---|---|---:|:---:|---:|
| H1 | HVGO | 3 | 4.8 | 2 × 2 | 452 |
| H2 | Vacuum residue | 3 | 14.6 | 6 × 2 | 2,361 |
| H3 | Kerosene | 2 | 4.5 | 2 × 2 | 581 |
| H4 | Kerosene pumparound | 2 | 11.5 | 3 × 2 | 1,265 |
| H5 | HVGO | 2 | 4.0 | 2 × 2 | 520 |
| H6 | Vacuum residue | 2 | 9.9 | 5 × 2 | 2,313 |
| H7 | Diesel | 2 | 3.7 | 2 × 2 | 430 |
| H8 | LVGO | 2 | 2.8 | 1 × 2 | 333 |
| H9 | Diesel pumparound | 2 | 4.9 | 2 × 2 | 571 |
| H10 | LVGO pumparound | 2 | 3.8 | 2 × 2 | 506 |
| H11 | Atmospheric overhead | 1 | 8.7 | not designed | (773 estimated) |
| H12 | Kerosene | 1 | 4.5 | 2 × 2 | 699 |
| H13 | Kerosene pumparound | 1 | 6.0 | 1 × 2 | 253 |
| H14 | HVGO | 1 | 3.1 | 2 × 2 | 521 |
| H15 | Diesel | 1 | 5.8 | 3 × 2 | 688 |
| H16 | LVGO | 1 | 5.2 | 1 × 2 | 790 |
| H17 | Diesel pumparound | 1 | 4.8 | 1 × 2 | 257 |
| H18 | LVGO pumparound | 1 | 4.9 | 1 × 2 | 208 |

Train 1 is before the desalter, train 2 the desalted crude, train 3 the stabilised crude. H11 condenses vapour, which the tool
does not model.

The total is within 2 % of the first estimate from assumed heat-transfer coefficients (12,507 m² for the same 17), although
individual exchangers differ by much more.

**Assumptions:** 25.4 mm carbon-steel tubes, 6.1 m long, 31.75 mm square pitch; shells up to 1.5 m; typical fouling factors.
DWSIM's density, viscosity and conductivity for the pseudo-components are not physical, so they are estimated from specific
gravity and temperature, with viscosities typical of a heavy sour crude. Viscosity matters: halving or doubling it moved the
single-path area from 9,129 m² to 7,670 or 11,525 m².

## 3. Economics

| | |
|---|---:|
| Heater duty saved | 105 MW |
| Fuel saved | US$17.9 million per year |
| Extra pumping power | US$0.1 million per year |
| Installed cost (78 shells, including H11) | US$22.4 million |

| Payback, years | Cost × 0.7 | Cost × 1 | Cost × 1.5 |
|---|---:|---:|---:|
| Fuel US$3/GJ | 1.5 | 2.1 | 3.2 |
| Fuel US$5/GJ (base) | 0.9 | **1.3** | 1.9 |
| Fuel US$10/GJ | 0.4 | 0.6 | 0.9 |

Basis: 8,000 h per year, 85 % furnace efficiency, Towler and Sinnott exchanger cost correlation escalated to a cost index of
800, installation factor 3.5. Cooling savings are not counted.

## 4. Changing the crude

The exchangers are kept as built. Each hot stream's flow is scaled to the new crude's yields, and the network temperatures and
heater duty are solved again. Yields come from a published assay, or from the [Crude Assay Predictor](<../Crude Assay Predictor>),
which estimates them from four lab tests (API gravity, sulphur, viscosity, acid number) without having seen that crude.

| Crude | Yields from | Vacuum residue | Heater duty | Extra fuel per year |
|---|---|---:|---:|---:|
| Design crude | model assay | 34.8 % | 44.8 MW | - |
| Basrah Heavy | full assay | 30.1 % | 46.7 MW | US$0.3 million |
| | four tests | 32.7 % | 46.3 MW | US$0.3 million |
| Upper Zakum (lighter) | full assay | 18.3 % | 51.9 MW | US$1.2 million |
| | four tests | 17.3 % | 52.2 MW | US$1.2 million |

A lighter crude has less vacuum residue, the hottest stream, so the crude reaches the furnace colder.

**Across 180 published assays (125 crudes)**, error in heater duty compared with using the full assay:

| Estimate of the new crude | Median | 90th percentile | Worst |
|---|---:|---:|---:|
| Four lab tests | 0.6 MW | 2.9 MW | 21.4 MW |
| Assume an average crude | 4.6 MW | 14.2 MW | 72.0 MW |

Accuracy is best for medium crudes (API 25-35: 90 % within 1.6 MW) and worst for light ones.

### Does furnace fuel change which crude to buy?
Rarely. In 6,000 simulated choices between five crudes (146 crudes, API 20-45), each crude's furnace fuel was subtracted from
its value to the refinery. Fuel costs US$0.24-0.30 per barrel, so it differs little between crudes.

| | Fuel US$5/GJ | Fuel US$10/GJ |
|---|---:|---:|
| Fuel changes which crude is truly best | 0.4 % | 1.0 % |
| Fuel changes what the four-test buyer picks | 0.6 % | 1.1 % |
| Error in predicted fuel cost changes the pick | 0.2 % | 0.5 % |

Product yields decide the purchase; preheat fuel can be left out of this screening step.

## Limitations
- Tower draw temperatures are inputs, not predictions.
- Amine and caustic circuits are simplified component splits.
- Exchanger design is screening level: no mechanical design, the slight boiling of crude in H7-H10 is ignored, and pressure
  budgets are not optimised between exchangers.
- The crude-change study is a simplified model, not a DWSIM re-simulation. Draw temperatures, exchanger UA and crude properties
  stay at design values, so results for very different crudes are rough.
- Steady state only: no fouling over time, start-up or control.

## Files

| File | Contents |
|---|---|
| `Crude_Vacuum_Refinery_HeatIntegrated.dwxmz` | Main model, solved, with the heat-recovery network |
| `Crude_Vacuum_Refinery.dwxmz` | Same process with no heat recovery (baseline) |
| `Flowsheet.pdf` | Whole flowsheet on one page |
| `CDU Flowsheet.pdf` | Flowsheet as exported from DWSIM |
| `REPORT.pdf` | Technical report on the DWSIM model |
| `heat_integration_report.txt` | Exchanger network read back from the model |
| `exchanger_rating_report.txt` | Two-path exchanger design |
| `economics_report.txt` | Savings, cost, payback, CO₂ |
| `crude_switch_report.txt`, `crude_switch_all_report.txt` | Performance on other crudes |
| `crude_fuel_decision_report.txt` | Effect of furnace fuel on which crude to buy |
| `build_scripts/` | All Python scripts |

## Running it

**Build the model** (needs DWSIM 10; about 4 minutes per build):

```
$env:HEAT_INTEGRATION = "0"; .\.venv\Scripts\python.exe build_scripts\build_refinery.py
.\.venv\Scripts\python.exe build_scripts\hen_design.py
$env:HEAT_INTEGRATION = "1"; .\.venv\Scripts\python.exe build_scripts\build_refinery.py
```

**Design the exchangers and cost them** (no DWSIM needed; install the shell-and-tube tool's `requirements.txt`):

```
python build_scripts\rate_preheat_train.py
python build_scripts\economics.py
```

**Test other crudes.** This also needs the packages and assay data of the
[Crude Assay Predictor](<../Crude Assay Predictor/README.md>). The data is downloaded from the publishers into a `crude-assays`
folder in the repository root, or pass its location:

```
python build_scripts\crude_switch.py <crude-assays folder>
python build_scripts\crude_switch_all.py <crude-assays folder>
python build_scripts\crude_fuel_decision.py <crude-assays folder>
```
