# Chemical Engineering Projects

A collection of chemical engineering process simulations and data science applications. Each project models an industrial process, from feed conditions through separation and product recovery.  

## Projects

### Crude and Vacuum Refinery Flowsheet with Heat Integration (DWSIM)

Heating crude oil for distillation is one of a refinery's largest fuel bills. This project models a 100,000 barrel-per-day crude and vacuum unit in DWSIM and designs the heat exchanger network that recovers that heat from the hot products, taking it through to the questions a plant would ask before spending money.

1. **Process model:** Desalting, crude and vacuum distillation, gas plant, sweetening and sulphur recovery, built by Python scripts.
2. **Heat integration:** Pinch analysis and a network of 18 crude preheat exchangers.
3. **Exchanger design:** Sizing and pressure-drop checks with the shell-and-tube tool below. The crude had to be split into two parallel paths to stay within pump pressure.
4. **Economics:** Fuel saved, installed cost, payback and CO₂ avoided.
5. **Crude flexibility:** How the same exchangers perform on other crudes, including from just four lab tests on a crude never seen before.

#### Results (compared with no heat recovery)

| Item | Value |
|---|---|
| Crude heater duty | 150 → 45 MW (70% less) |
| Net saving | US$17.7 million per year |
| Installed cost / payback | US$22.4 million / 1.3 years |
| CO₂ avoided | 200,000 t per year |
| Heater duty predicted from four lab tests | 0.6 MW median error over 180 assays |

Preheat furnace fuel changes which crude is the better buy in less than 1% of simulated choices (at US$5/GJ), so product yields are what decide the purchase.

Screening-level estimates. Assumptions and limitations are in the [project README](<Crude and Vacuum Refinery Flowsheet with Heat Integration (DWSIM)/README.md>).

---

### Which Crudes Need a Full Assay?

Refiners pick crude cargoes before a full assay is available, and the wrong pick costs money on every barrel. This project estimates a crude's distillation yields and sulphur from four quick lab tests (API gravity, sulphur, viscosity and acid number), then measures the estimate by the purchase decision it leads to.

1. **Data:** 182 published assays of 126 crudes from four companies, put on the same five cuts.
2. **Prediction:** Machine learning models with calibrated error bars, tested on crudes they never saw.
3. **Valuation:** A refinery linear program prices each crude.
4. **Decision:** A buying simulation shows when the uncertainty changes which crude gets bought, and which cargoes are worth a full assay.

#### Results (choosing the best of five unseen crudes, 2025 product prices)

| How each crude is estimated | Picks the best one | Value lost per barrel |
|---|---|---|
| API gravity alone | 54% | $0.80 |
| Four lab tests | 74% | $0.27 |
| Four tests + simulated distillation (estimated) | 88% | $0.05 |

Dollar values come from a small model refinery, so read them as comparisons between methods. Details are in the [project README](<Crude Assay Predictor/README.md>).

---

### Shell-and-Tube Heat Exchanger Design Tool

This project builds a Python package for the preliminary thermal, hydraulic and mechanical design of shell-and-tube heat exchangers. Given the two process streams, a target duty and pressure-drop limits, it either rates a fixed geometry or searches for the smallest exchanger that meets every constraint. It runs as a library, a JSON command-line tool, or a local web page.

**[Try it online](https://voidsyntax-dev.github.io/Chemical-Engineering-Projects/)** (runs in your browser, nothing to install).

The workflow runs in stages:

1. **Input checks:** Streams, geometry and constraints are read from JSON with strict validation for unknown fields, types and NaN values. The hot duty, cold duty and target duty must agree within 2 %, so an inconsistent energy balance is rejected before any calculation.
2. **Thermal model:** Heat duty, LMTD with the F-correction for one shell pass and multiple tube passes, and tube-side coefficients that blend continuously through the laminar–turbulent transition, with Sieder–Tate wall correction. Rating uses effectiveness–NTU, so both stream energy balances close.
3. **Shell side:** Bell–Delaware method following Taborek/Serth, with the five correction factors for baffle cut, leakage, bypass, unequal spacing and laminar flow. Shell pressure drop uses the window, cross-flow and end-zone terms. A Kern estimate is kept for comparison.
4. **Hydraulics:** Tube-side pressure drop with Colebrook–White friction, plus return losses.
5. **Design solver:** Searches tube count, tube passes, shell diameter and baffle spacing. The shell diameter is derived from the tube count so the bundle physically fits. A design is accepted only if it meets duty, outlet temperatures, both pressure-drop limits and the TEMA baffle-spacing limits. When one shell is not enough, it can split the duty between shells in series and parallel.
6. **Mechanical screening and reporting:** Tube-sheet thickness, a vortex-shedding vibration screen and a cost proxy. Results go to a text report and an Excel report. In the web interface, one **Run** button finds the best design and shows pass/fail checks.

**Objective:** meet the target duty with the least heat-transfer area while staying within the pressure-drop limits.

#### Results (sample case: 4.18 kg/s process stream cooled 150 → 100 °C by 2.0 kg/s water heated 20 → 80 °C)

| Item | Value |
|---|---|
| Duty (target 501.6 kW) | 501.6 kW |
| Selected geometry | 48 tubes (19.05 mm OD, 5 m), 4 tube passes, 0.22 m shell ID |
| Heat-transfer area | 14.4 m² |
| LMTD / F-correction | 74.9 K / 0.903 |
| h tube / h shell / U | 4,072 / 831 / 516 W/(m² K) |
| Tube ΔP (limit 200 kPa) | 18.2 kPa |
| Shell ΔP (limit 100 kPa) | 18.9 kPa |
| Bell–Delaware factors Jc, Jl, Jb | 1.06, 0.71, 0.72 |

The solver reduced the 240-tube, 0.65 m trial geometry to a 48-tube design that passes all checks: duty, outlet temperatures, pressure drop, baffle spacing and vibration. Both outlet temperatures match the specification to within 0.0001 K. The 205 tests cover the thermal, Bell–Delaware, rating, mechanical, CLI and web-interface modules, and a comparison with published worked examples from Sinnott and Kern.

---

### Reinforcement Learning Control of a Van de Vusse CSTR

This project trains a reinforcement learning (RL) controller for a jacketed CSTR running the Van de Vusse reactions (A → B → C, 2A → D), where B is the desired product. The controller manipulates the feed rate and jacket cooling duty to hold the product concentration at a set-point while keeping the reactor below 130 °C. It is benchmarked against an industrial PI scheme and a nonlinear model predictive controller (MPC).

The workflow runs in stages:

1. **Process model:** Material, energy and jacket balances with Arrhenius kinetics, a side reaction, and a cooling-only jacket, using literature parameters (Klatt & Engell, 1998). The model is checked against the published steady state, a mass-balance closure test, and a reference ODE solver.
2. **Realistic plant environment:** The model is wrapped as a Gymnasium environment with a 20 s dead time and thermocouple lag on temperature, a 30 s analyzer delay on concentrations, measurement noise, valve saturation and rate limits. Each episode adds feed-temperature drift, fouling, coolant capacity loss and kinetic mismatch.
3. **Baselines:** A dual PI controller (concentration ← feed rate, temperature ← jacket duty) tuned by grid search, and a nonlinear MPC (CasADi + IPOPT, 200 s horizon) with a disturbance observer for offset-free tracking.
4. **RL training:** A PPO agent is first trained from scratch on a GPU, then retrained as MPC-guided PPO. This combines behaviour cloning from MPC demonstrations, PPO with an imitation term that decays over training, and DAgger rounds in which the MPC corrects the agent's own trajectories.
5. **Robustness:** The agent gets error-memory inputs (5- and 20-min error averages) and is trained over a wide range of kinetic mismatch (±15%). It is then tested on a held-out "hard" set (kinetics 15–22% off nominal) never used in training or model selection.

**Objective:** track the product concentration cB while respecting the temperature limit and limiting valve movement.

#### Results (20 identical scenarios per set, mean |cB − set-point| in mol/L)

| Test set | PI | Nonlinear MPC | MPC-guided PPO |
|---|---|---|---|
| Nominal plant | 0.078 | 0.011 | 0.013 |
| Perturbed plant | 0.093 | 0.030 | 0.032 |
| Hard, held out | 0.110 | 0.046 | 0.046 |
| Compute per decision | ~0 | 10–34 ms | 0.6 ms |

On the held-out set the RL controller matches nonlinear MPC on tracking at about 1/20–1/50 of the computation per decision, with no online optimisation. No controller had a thermal runaway or time above 130 °C in any test. PI error is 3–8× higher, because the two loops interact, the product gain changes sign near the optimum, and the process has dead time.

---

### Soft Sensor for Ethylbenzene Production

This project builds a soft sensor that estimates the outlet composition of a CSTR producing ethylbenzene and diethylbenzene from benzene and ethylene. The composition is hard to measure online, so the sensor predicts it from easy-to-measure temperatures, pressures, flows, level, and controller setpoints.

The workflow runs in stages:

1. **Data:** Dynamic history from an Aspen Dynamics model of the reactor. Inputs are varied with random step changes in the reactor temperature and level setpoints, the flow setpoints, and the feed and utility conditions. Each run is logged at 0.01 h.
2. **Normal-operation filter:** Rows where the reactor, level, or setpoints leave the normal band are removed, so the model learns only the operating range it will be used in.
3. **Lag features:** Past values of each measurement are added, computed within continuous segments so no feature crosses a gap in the data.
4. **Time-based split:** The first 70% of time is used for training and the last 30% for testing. Random splitting is avoided because neighboring samples are highly correlated.
5. **Model comparison:** A mean baseline, Ridge, PLS, random forest, SVR, a multilayer perceptron, and gradient boosting are trained for each target. The MLP architecture for diethylbenzene was tuned by time-ordered cross-validation on the training data. The ethylbenzene MLP uses a fixed architecture of (32, 16).
6. **Deployment:** The selected model for each target is saved with its scaler, feature list, lag settings, normal-band limits, and sampling interval, so the same preprocessing can be applied to new data.

**Targets:** outlet mole fractions of ethylbenzene and diethylbenzene.

#### Results (held-out test period, last 30% of time)

| Target | Selected model | RMSE | MAE | R² |
|---|---|---|---|---|
| Ethylbenzene | MLP (32, 16) | 0.004900 | 0.003548 | 0.979 |
| Diethylbenzene | MLP (16,) | 0.000042 | 0.000027 | 0.892 |

Mean baseline for comparison: ethylbenzene R² of −0.001, diethylbenzene R² of −0.048. Ridge scored 0.973 for ethylbenzene and 0.733 for diethylbenzene.

---

### Fault Detection and Diagnosis for the Tennessee Eastman Process

This project builds fault detection and diagnosis systems for the Tennessee Eastman Process (TEP), a standard benchmark plant with a reactor, condenser, separator, stripper and recycle loop under closed-loop control. The controllers hide faults, so the monitors must pick up small changes in 52 measured and manipulated variables and name the fault behind them.

The workflow runs in stages:

1. **Data and simulator check:** The Rieth et al. (2017) dataset is used with its official train and test split, with 500 runs for each of 20 faults. The Downs and Vogel Fortran model is compiled and reproduces the published normal operating point within 0.24%.
2. **PCA baseline:** T² and SPE statistics with control limits set only from held-out normal runs. Diagnosis uses contribution plots.
3. **Learned models:** XGBoost on windowed features, and an LSTM autoencoder trained on normal data only with a classifier head for diagnosis (trained on a Kaggle GPU).
4. **Fixed alarm rule:** Every model alarms when its score stays above the 99th-percentile limit for 3 samples in a row. Test data never sets a threshold or picks a model.
5. **Evaluation and leakage checks:** Detection rate, false-alarm rate, delay and diagnosis accuracy for each fault, with 95% intervals over 5 seeds. Results above 99% go through leakage checks.

**Faults:** 20 process faults, including steps, random variations, drifts and valve sticking.

#### Results (official test split, mean over 20 faults and 5 seeds)

| Model | Samples in alarm | False alarms | Diagnosis accuracy |
|---|---|---|---|
| PCA | 62.6% | 0.06% | 64.3% |
| LSTM autoencoder | 74.6% | 0.66% | 81.8% |
| XGBoost | 82.7% | 0.20% | 86.5% |

No model reaches 99% detection on 14 of 20 faults. Faults 3, 9 and 15 are the hardest: the best detection is 10.6%, 3.1% and 1.1%. The leakage checks found no problem.

Dataset: Rieth et al. (2017), Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation (Harvard Dataverse).

---

### Day-Ahead Solar and Wind Generation Forecasting for Belgium

This project forecasts Belgium's national solar PV, onshore wind and offshore wind generation 1 to 24 hours ahead, with 10/50/90% prediction intervals. The focus is avoiding leakage: every input was really available when the forecast was issued. In particular, the weather inputs are the forecasts actually published by then, not the weather that later happened.

The workflow runs in stages:

1. **Data:** Elia open data gives generation and monitored capacity every 15 minutes, averaged to hourly. The weather inputs are archived ECMWF IFS 9 km forecast runs (00 and 12 UTC) at 7 points over Belgium, from the Open-Meteo Single Runs API. Forecasts were issued from March 2024 to May 2025.
2. **Issue-time enforcement:** A forecast run is used only 7 h after it starts, so forecasts are issued at 07:00 and 19:00 UTC, and lead L uses forecast step 7 + L. Lagged generation comes only from at least 1 h before issue time. Assertions check both rules on every row.
3. **Feature engineering:** Solar features are irradiance, cloud cover, clear-sky index and sun position (pvlib). Wind features are 100 m wind speed and its cube, air density, wind power density, shear and direction. Lagged capacity factors are added for all three. The targets are capacity factors based on the capacity known at issue time.
4. **Leak-free split:** The test set holds forecasts issued from 1 March 2025. The training set holds only targets observed before that date. The number of boosting rounds is chosen on the last 60 days of training data with the same rule. Hyperparameters are fixed in advance.
5. **Models and baselines:** Each technology gets one LightGBM point model and three quantile models. They are compared with same-hour persistence, last-value persistence, clear-sky-scaled persistence for solar, and an isotonic power curve on forecast wind speed for wind.
6. **Scoring:** nMAE and nRMSE are in % of capacity. Solar is scored on daytime hours only. Offshore leaves out curtailed hours and a window when one wind farm is missing from Elia's data.

**Targets:** hourly solar PV, onshore wind and offshore wind generation for Belgium.

#### Results (held-out test period, March–May 2025, nRMSE in % of capacity)

| Model | Solar (daytime) | Onshore wind | Offshore wind |
|---|---|---|---|
| Persistence (same hour) | 12.55 | 12.80 | 26.08 |
| Strongest simple baseline | 12.60 | 4.39 | 11.11 |
| LightGBM | 5.81 (+54%) | 3.94 (+10%) | 8.57 (+23%) |
| Elia's own day-ahead forecast | 5.05 | 4.08 | 8.85 |

The strongest simple baseline is clear-sky persistence for solar and the power curve for wind. LightGBM beats Elia's operational forecast for both onshore and offshore wind, and comes within 0.8 points of it for solar. Training the same model on reanalysis weather would have overstated its wind accuracy by 11–14%. The 10–90% intervals contain 72–74% of actual values against an 80% target.

Data: Elia Open Data (ods031, ods032) and ECMWF IFS forecasts via the Open-Meteo Single Runs API.

---

### Predictive Maintenance of Milling Machine

This project develops a machine learning model that predicts equipment failure from operating conditions, so that maintenance can be scheduled before a breakdown occurs. 

The workflow runs in stages:

1. **Data and quality checks:** 10,000 machine readings covering air and process temperature, rotational speed, torque, tool wear, and machine type. Conflicting failure labels are identified and handled.
2. **Feature engineering:** derived variables such as temperature difference, mechanical power, and torque-to-speed ratio that capture operating conditions linked to failure.
3. **Model comparison:** eleven models, including a baseline, are trained and tuned, with validation designed to avoid data leakage and to respect the time order of the data. Seven resampling strategies (including SMOTE, ADASYN and SMOTE-Tomek) are compared for the 3.4% failure class.
4. **Threshold selection:** the decision threshold is set to minimise expected cost, where a missed failure is ten times as costly as a false alarm.
5. **Deployment:** the selected gradient boosting model is saved with its threshold and feature settings, along with an input-validated prediction function.

#### Results (chronological hold-out set, 68 failures)

| Metric | Gradient boosting |
|---|---|
| PR-AUC | 0.905 |
| ROC-AUC | 0.974 |
| Precision (failure class) | 0.950 |
| Recall (failure class) | 0.838 |
| F1 (failure class) | 0.891 |

At the cost-optimal threshold, the model catches about 84% of failures with 95% precision.

Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository).

---

### Biodiesel Production Unit

This project models a base-catalyzed biodiesel plant that converts vegetable oil and methanol into fatty acid methyl esters (FAME), the main component of biodiesel, with glycerol as a byproduct.

The process runs in stages:

1. **Feed preparation:** Oil and methanol are mixed and pumped through a heat exchanger to bring them to reaction temperature. A sodium hydroxide (NaOH) catalyst is added to the stream.
2. **Transesterification:** The mixture enters a reactor, where triglycerides in the oil react with methanol to form methyl esters and glycerol.
3. **Separation:** The reactor output goes to a methanol column, which recovers excess methanol for recycling. The remaining stream passes to an ester column, which separates the crude FAME from the heavier phase.
4. **Purification:** The crude ester is neutralized with phosphoric acid (H3PO4), washed with water in a wash column, and filtered to remove solids.
5. **Recovery and recycle:** Unreacted oil and methanol are recovered and recycled, and the water and glycerol streams are separated out.

The flowsheet gives the final FAME product, glycerol, and aqueous waste streams as outputs.

#### Results (steady-state solution)

| Item | Value |
|---|---|
| Oil feed | 1,050 kg/h |
| One-pass ester conversion | 96.4% |
| Methanol recovery (recycle loops) | 94.0% |
| FAME product purity | 99.7 wt% ester (meets EN 14214 limits) |
| Share of heating duty in vacuum columns | 75% |
| Net heating duty | ~125 kW |

## Repository Structure
```
Chemical-Engineering-Projects/
├── Crude and Vacuum Refinery Flowsheet with Heat Integration (DWSIM)/          # DWSIM model, exchanger design, economics, crude comparison
├── Crude Assay Predictor/                                                      # Assay prediction from lab tests, refinery LP, buying simulation
├── Shell and Tube heat exchanger design/                                       # Design package, CLI, web interface, examples, tests
├── RL Control Valve/                                                           # Gymnasium env, PI/MPC baselines, PPO training, models
├── Soft Sensor for Ethylbenzene Production/                                    # CSTR Simulation, Model files
├── Tennessee Eastman fault detection/                                          # Simulator check, PCA/XGBoost/LSTM models, report
├── Clean energy prediction/                                                    # Datasets, LightGBM training script, leakage notes
├── Predictive Maintenance of Milling Machine/                                  # Dataset, model and report
├── Biodiesel production Unit/                                                  # Biodiesel production process model
├── LICENSE
└── README.md
```

## Requirements

- **Crude and Vacuum Refinery with Heat Integration:** DWSIM 10 for the model. The exchanger design and economics scripts need only the Shell-and-Tube tool's requirements.txt; the crude comparison also needs the Crude Assay Predictor's requirements and data.
- **Which Crudes Need a Full Assay?:** requirements.txt (pip install -r requirements.txt). The assay spreadsheets are downloaded from the publishers (see its README).
- **Shell-and-Tube Heat Exchanger Design Tool:** requirements.txt (pip install -r requirements.txt)
- **Reinforcement Learning Control of a Van de Vusse CSTR:** requirements.txt (pip install -r requirements.txt)
- **Soft Sensor for Ethylbenzene Production:** requirements.txt (pip install -r requirements.txt)
- **Fault Detection and Diagnosis for the Tennessee Eastman Process:** requirements.txt (pip install -r requirements.txt)
- **Day-Ahead Solar and Wind Generation Forecasting for Belgium:** requirements.txt (pip install -r requirements.txt)
- **Predictive Maintenance of a Milling Machine:** requirements.txt (pip install -r requirements.txt)
- **Biodiesel Production Unit:** Aspen Plus V15
