# Crude and Vacuum Refinery Flowsheet with Heat Integration (DWSIM)

A DWSIM 10 model of a 100 kbpd crude unit with vacuum distillation, a gas plant, sweetening, sulphur recovery and a crude preheat heat-exchanger network.

## Files
- `Crude_Vacuum_Refinery_HeatIntegrated.dwxmz`: the main model, with the heat-recovery network. Solved results are stored in the file.
- `Crude_Vacuum_Refinery.dwxmz`: the same process heated entirely by utilities, used as the baseline for the exchanger design.
- `Flowsheet.pdf`: the whole flowsheet on one vector page, drawn with DWSIM's own unit icons. Zoom in to read it.
- `heat_integration_report.txt`: exchanger table read back from the solved model.
- `build_scripts/`: Python scripts that build and solve the model through DWSIM's automation interface.

## Process basis
- Arab-Heavy-type crude: 589,000 kg/h, 27.6 API, 2.85 wt % sulphur, 11 PTB salt.
- Peng-Robinson with DWSIM's NestedLoops_v2 flash.
- Crude is described by 19 real compounds and 11 pseudo-components (`assay.py`).

## Sections
- Desalting, then a pre-fractionator with condenser, drum and reboiler.
- Atmospheric unit with stripping steam, and a vacuum unit.
- Two debutanisers, a deethaniser and a depropaniser (rigorous DWSIM columns), with LPG and fuel-gas amine treating.
- Naphtha and LPG mercaptan sweetening.
- Claus sulphur recovery (thermal stage, three catalytic stages, sulphur pit cooler) and tail-gas incinerator.
- Crude preheat network of 18 exchangers on three trains, with three trim heaters.

## Cuts

| Cut | TBP window, C | Draw temperature |
|---|---|---|
| Naphtha | IBP-150 | 118 C (overhead) |
| Kerosene | 150-250 | 215 C |
| Diesel | 250-340 | 285 C |
| AGO | 340-375 | 335 C |
| LVGO | 375-470 | 285 C |
| HVGO | 470-570 | 345 C |
| Vacuum residue | 570+ | 375 C |

Yields, wt % of crude: naphtha 7.1, kerosene 16.4, diesel 13.2, AGO 4.3, LVGO 12.6, HVGO 12.8, vacuum residue 32.1.
Mass balance closes to 100 % and the sulphur balance closes.

## Heat integration
Pinch analysis (minimum approach 15 K) gives a minimum hot utility of about 28 MW. The designed network recovers about 107 MW,
roughly 90 % of the target. Crude-train heater duty falls from about 150 MW to 45 MW (about 70 % less); the vacuum furnace
(about 15 MW) is unchanged. The largest remaining heater is the atmospheric furnace at about 39 MW.

## Running it
Run from the project folder, in this order (about 4 minutes per build):

```
$env:HEAT_INTEGRATION = "0"; .\.venv\Scripts\python.exe build_scripts\build_refinery.py
.\.venv\Scripts\python.exe build_scripts\hen_design.py
$env:HEAT_INTEGRATION = "1"; .\.venv\Scripts\python.exe build_scripts\build_refinery.py
```

## Limitations
- The crude and vacuum towers are cut-point splitters with set draw temperatures and pumparound duties, not tray-by-tray columns.
  DWSIM's rigorous solvers would not converge on this wide-boiling feed. Draw temperatures are inputs, not predictions.
- Exchanger areas are estimates from typical heat-transfer coefficients, with no rigorous rating or pressure-drop design.
- Amine and caustic circuits are simplified component splits.
- DWSIM cannot order a flowsheet this large, so some streams are tied back with Recycle blocks. Re-run the build after changing
  upstream conditions.


