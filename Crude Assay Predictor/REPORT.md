# When does a predicted crude assay change which crude you buy?

## 1. The problem

A refinery buying crude wants to know what each cargo will turn into: how much naphtha, kerosene, diesel, vacuum gas oil (VGO) and residue, and how much sulfur sits in each. A full assay answers that but is slow and costly. API gravity, total sulfur, viscosity and total acid number (TAN) are quick.

Estimating an assay from quick tests is established practice. An estimation error only matters, though, if it **changes a decision**. This project measures how often it does, what that costs, and whether the model can warn you in advance.

## 2. Data

183 assay spreadsheets from Equinor, ExxonMobil, BP and TotalEnergies. One TotalEnergies file had broken formulas and was dropped, leaving **182 assays of 126 crudes**. Two lack a TAN value, so modelling uses 180.

The publishers cut crude at different temperatures and report viscosity at different temperatures, so each assay was converted to a common basis:

- **Five cuts:** naphtha below 150 °C (with gases), kerosene 150–230, diesel 230–350, VGO 350–550, residue above 550.
- **Yields** were read from each assay's distillation curve.
- **Cut sulfur and density** were re-cut by interpolating cumulative sulfur mass and cumulative volume, which conserves the totals.
- **Viscosity** was moved to 40 °C with the Walther equation.

**Checks.** For all 182, sulfur added up over the five cuts matches the whole-crude value (within 15%, or 0.05 wt%), and density matches within 2%. Where two publishers cover the same crude, the typical difference is 0.5 °API and about 1 wt% in yields.

## 3. Prediction

Seven methods and an ensemble were compared with 10-fold cross-validation, repeated five times. All versions of a crude were kept in the same fold, so a model is never tested on a crude it has seen under another publisher's name.

| Method | Mean yield error (wt%) | Mean cut-sulfur error (wt%) |
|---|---|---|
| Average crude (no information) | 6.76 | 0.206 |
| API-gravity correlation | 2.69 | 0.072 |
| Gradient boosting | 2.30 | 0.072 |
| Nearest neighbours | 2.25 | 0.068 |
| Extra trees | 2.10 | 0.067 |
| Gaussian process | 2.07 | 0.070 |
| Quadratic regression | 2.01 | 0.073 |
| **Ensemble** (Gaussian process + extra trees + quadratic) | **1.92** | **0.064** |

Cut sulfur is learned as a ratio to whole-crude sulfur, which is measured. That alone makes even the simple methods good at sulfur, so the models differ mainly on yields.

![Predicted against measured](figures/2_predicted_vs_measured.png)

## 4. Error bars

Error bars use conformal prediction: the model's errors on training crudes it had not seen, scaled by how unsure the Gaussian process is about the new crude. An 80% bar should contain the truth 80% of the time. On held-out crudes it does so **79–84%** of the time for all nine properties, and 90% bars contain it 89–92% of the time.

## 5. The buying simulation

**Refinery.** A linear program with a reformer, a hydrotreater, a fluid catalytic cracker, a hydrocracker, a coker and a sulfur plant. It decides where each stream goes to maximise revenue minus processing cost, subject to unit capacities, a 91 research octane minimum on gasoline, sulfur limits on jet and two fuel-oil grades, and a hydrogen balance. Unit yields, octane numbers, capacities and costs are assumptions, the same for every crude.

**Prices.** 2025 annual average spot prices from the [US Energy Information Administration](https://www.eia.gov/dnav/pet/pet_pri_spt_s1_a.htm): gasoline $2.017/gal, jet $2.114, ultra-low-sulfur diesel $2.222 (all US Gulf Coast) and propane $0.750 (Mont Belvieu), converted to $/tonne with typical densities. Naphtha, high-sulfur gasoil, fuel oils, residue and coke have assumed ratios to diesel. The model values a typical light sweet crude at $80/bbl against a 2025 Brent average of $69.

**Decision.** A buyer is offered five crudes and takes the one with the largest value minus price. Offered prices follow what the market can see from API gravity and sulfur, plus a random premium or discount (standard deviation $1/bbl) per offer. This was repeated over 200 product-price scenarios, 6,000 decisions per case, using the 146 crudes between 20 and 45 °API.

| Method | Different crudes: right / loss per bbl | Similar crudes (±3 API): right / loss |
|---|---|---|
| No prediction | 40% / $1.30 | 39% / $1.26 |
| API-gravity correlation | 54% / $0.80 | 51% / $0.85 |
| Nearest neighbours | 71% / $0.34 | 68% / $0.36 |
| ML ensemble | 74% / $0.27 | 72% / $0.29 |
| ML, averaged over error bars | 74% / $0.26 | 72% / $0.28 |
| ML with simulated distillation (section 7) | 88% / $0.05 | 87% / $0.06 |

Averaging over the error bars before choosing gains almost nothing. The error bars earn their keep elsewhere (below).

### When does the error flip the choice?

![Flips by gap](figures/4_flips_by_gap.png)

It depends mostly on how close the best two crudes really are: wrong about half the time within $0.25/bbl, about 25% at $1–1.5, about 6% beyond $3.

### Which property matters?

| Scenario (different crudes) | Loss per bbl |
|---|---|
| ML prediction as it is | $0.27 |
| Same, but yields exact | $0.03 |
| Same, but cut sulfur exact | $0.28 |

Effort to improve the estimate should go into yields. In this refinery model, perfect sulfur gives no measurable gain.

### Which cargoes deserve a lab assay?

The model reports how often its chosen crude stays best across the plausible versions of each assay. That figure is well calibrated:

![Confidence check](figures/6_confidence_check.png)

So if the lab can only handle some cargoes, send the doubtful ones. Testing 30% of decisions, chosen this way, cuts the loss from $0.26 to $0.11 per barrel; choosing them at random only reaches $0.18.

![Which to test](figures/5_which_to_test_in_lab.png)

## 6. Trying to break it

**A publisher the model has never seen.** Train on three, test on the fourth (also removing the tested crudes from training):

| Held-out publisher | API-gravity rule, yield error | Ensemble |
|---|---|---|
| BP | 2.44 | 1.62 |
| Equinor | 2.77 | 1.98 |
| ExxonMobil | 2.64 | 1.87 |
| TotalEnergies | 3.00 | 2.38 |

**A different refinery.** With no coker, no hydrocracker, a smaller sulfur plant, or much larger units, the ensemble's loss stays between $0.25 and $0.31 and the ML methods stay far ahead of the API-gravity rule. The one change in order: with large units and similar crudes, plain quadratic regression edged the ensemble ($0.30 against $0.31).

**Different price noise.** With offer premiums of $0.5 or $2/bbl instead of $1, the ranking is again unchanged.

**Versus an older lab assay.** For the 32 crudes with more than one assay, using a *different real assay of the same crude* lost $0.29/bbl, while predicting from four tests of the cargo itself lost $0.20. Crude quality drifts between samples, so fresh quick tests can beat an old full assay. The sample is small.

**Is the ML needed?** Mostly not the exotic part. Quadratic regression on the four tests loses $0.30/bbl against $0.26 for the ensemble and $0.76 for the API-gravity rule (same stress-test run).

**Which quick tests are worth running?**

| Inputs | Yield error (wt%) |
|---|---|
| All four | 1.92 |
| Without viscosity | 2.27 |
| Without API gravity | 2.16 |
| Without sulfur | 2.16 |
| Without TAN | 1.88 |

Viscosity helps most. TAN adds nothing to predicting yields and cut sulfur.

**Would more data help?** Error falls from 2.6 wt% with 20 training crudes to 2.1 with 40, then only to 1.9 with about 110. More crudes of the same kind would add little.

## 7. What one more test would buy

Since yields drive the losses, the natural extra measurement is simulated distillation (ASTM D7169), a gas chromatography run that reports how much of the crude boils off by any temperature. Three readings were added to the model's inputs: 150, 350 and 550 °C.

| Yield error (wt%) | Four tests | With distillation |
|---|---|---|
| Naphtha | 2.2 | 1.0 |
| Kerosene | 1.3 | 1.1 |
| Diesel | 2.4 | 1.2 |
| VGO | 1.7 | 1.0 |
| Residue | 1.9 | 0.7 |

The buyer then picks the best crude 88% of the time instead of 74%, and the loss falls from $0.27 to $0.05 per barrel.

**This is an estimate, probably optimistic.** No separate D7169 results are published with these assays, so each reading was taken from the assay's own distillation yields with an assumed random error of 1 wt%. It does not capture any systematic difference between simulated and physical distillation.

## 8. Lab error in the quick tests

Two labs testing the same sample will not report the same numbers. ASTM calls the gap exceeded only one time in twenty the *reproducibility*.

| Test | Method | Reproducibility used | Source |
|---|---|---|---|
| Density (API gravity) | ASTM D5002 | 0.00412 × density | The standard, 2013 edition |
| Total sulfur | ASTM D4294 | 1.9182 × S^0.6446 (S in mg/kg) | The standard, 2008 edition |
| Viscosity | ASTM D445 | 7.4% of reading | Secondary source (residual fuel figure); none found for crude |
| Acid number | ASTM D664 | 44% of reading | [Secondary source](https://www.machinerylubrication.com/Read/1052/acid-number-test) (used-oil figure); none found for crude |

Each crude was "re-measured" 100 times with this scatter (standard deviation = reproducibility / 2.77) and predicted again.

- Predictions typically move by about 0.2 wt% in yields, against a model error of about 2 wt%.
- The 80% error bars still contain the truth 75–81% of the time with noisy inputs. VGO sulfur is the weakest; widening the bars to include lab error brings it from 75% to 79%.
- Buying decisions barely change: in a shorter version of the simulation, the best crude is picked 74.4% of the time with exact test results and 73.6% with lab error; loss $0.26 against $0.27 per barrel.

`predict.py` includes lab error in the bars it prints.

## 9. Different prices

The shorter simulation was repeated with a different, round set of assumed prices.

| Method | 2025 prices: right / loss per bbl | Assumed prices: right / loss |
|---|---|---|
| API-gravity correlation | 54% / $0.77 | 51% / $0.93 |
| Nearest neighbours | 70% / $0.34 | 68% / $0.43 |
| ML ensemble | 74% / $0.26 | 73% / $0.32 |

The ranking is unchanged.

## 10. Limitations

- The refinery model is small. It has no alkylation, no cetane, freeze point or vapour pressure limits, and no cut-point optimisation or multi-period planning. Unit yields and octane numbers do not vary with the crude, and capacities and costs are assumptions that have not been checked against a real refinery. Dollar figures compare methods; they are not a real refinery's margin.
- Each decision runs one crude at a time. Real refineries blend, which would soften some errors.
- The size of the losses depends on the assumption that the market prices crude from API gravity and sulfur plus noise.
- The published assay is treated as the truth, though labs differ from each other by about 1 wt% in yields.
- The three members of the ensemble were chosen after seeing the cross-validation results, so its lead over any single method is slightly optimistic.
- The data is mostly internationally traded crude. No Indian domestic crude is included. Unusual crudes have few close relatives in the data, so treat their predictions with more caution.

## Sources

Assay data: Equinor, ExxonMobil, BP, and TotalEnergies (Source: TotalEnergies). The raw files are not redistributed with this project. Test methods: ASTM D5002, D4294, D445, D664 and D7169. Prices: US Energy Information Administration.
