# Soft Sensor for Ethylbenzene Production

Estimates the outlet mole fractions of ethylbenzene (ETBENZ) and diethylbenzene (D-ETBENZ) from a CSTR using measurements a plant already has: temperatures, pressures, flows, level and controller set-points.

Benzene is alkylated with ethylene to ethylbenzene, which can react further to diethylbenzene. Online composition analysis is slow, so a soft sensor gives an estimate in between.

## Results

Held-out test period (last 30% of time):

| Target | Best model | RMSE | MAE | R² |
|---|---|---|---|---|
| Ethylbenzene | MLP (32, 16) | 0.004900 | 0.003548 | 0.979 |
| Diethylbenzene | MLP (16,) | 0.000042 | 0.000027 | 0.892 |

R² of all models compared:

| Model | Ethylbenzene | Diethylbenzene |
|---|---|---|
| Mean (baseline) | -0.001 | -0.048 |
| Ridge | 0.973 | 0.733 |
| PLS (5 components) | 0.946 | 0.557 |
| Random forest | 0.875 | 0.329 |
| SVR (RBF) | 0.957 | 0.613 |
| MLP | **0.979** | **0.892** |
| Gradient boosting | 0.919 | 0.413 |

Permutation importance shows that both models rely mainly on the reactor temperature set-point and the reactor heat duty.

## Method

1. **Data:** 20,000 samples (200 h, one every 0.01 h) from an Aspen Dynamics simulation of the reactor.
2. **Inputs:** four set-points (`TC.SP`, `LC.SP`, `FCE.SP`, `FCB.SP`) and twelve measurements (reactor temperature, duty, level and pressure; outlet temperature and pressure; flow, temperature and pressure of both feeds).
3. **Normal-operation filter:** rows outside the normal operating band are removed. In this dataset no rows fell outside it.
4. **Lag features:** each variable at 1, 2, 5, 10 and 20 samples back, giving 96 features. Constant ones are dropped, leaving 60.
5. **Time-based split:** first 70% for training (13,986 rows), last 30% for testing (5,994 rows). A random split would leak information between neighbouring samples.
6. **Scaling:** fitted on the training data only.
7. **Saving:** the best model for each target is saved with its scaler, feature list, lags, normal band and sampling interval.

## Files

| File | Contents |
|---|---|
| `Soft Sensor Model trained.ipynb` | Data preparation, model comparison, plots and model saving |
| `Soft Sensor Model SS.apwz` | Aspen Plus steady-state model |
| `Soft Sensor Model DS.dynf` | Aspen Dynamics model |
| `requirements.txt` | Python dependencies |

## Running it

```
pip install -r requirements.txt
```

The training data (`predicted_20000_full.csv`) is not in this repository. The notebook was run on Kaggle; change `DATA_PATH` in the data-loading cell to point to your copy of the file, then run all cells.

## Limitations

- The data is simulated, from one run with one test period. Performance on a real plant is not tested.
- Model settings are fixed; no systematic hyperparameter search is included.
- About 1.2% of test feature values fall outside the training range, which tree models cannot extrapolate to.
- A deployed sensor would need periodic correction against a real analyser.
