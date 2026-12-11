# Predictive Maintenance of a Milling Machine

A machine learning model that predicts machine failure from operating conditions, so that maintenance can be scheduled before a breakdown.

## Files
- `Predictive_Maintenance.ipynb`: data checks, feature engineering, model comparison, explainability and inference.
- `predictive_maintenance.csv`: the dataset, 10,000 machine readings.
- `best_predictive_maintenance_model.joblib`: the saved gradient boosting model with its threshold and feature list.
- `Predictive Maintenance Report.pdf`: project report.
- `requirements.txt`: Python packages.

## Data
The AI4I 2020 predictive maintenance data, taken from [Kaggle](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification). It is a synthetic dataset.

- Inputs: machine type (L, M, H), air temperature, process temperature, rotational speed, torque and tool wear.
- Target: failure or no failure. 339 of 10,000 rows (3.4 %) are failures.
- `Failure Type` is left out of the inputs because it would leak the answer.
- 27 rows have a `Target` that contradicts their `Failure Type`. They are removed for the failure-type model only.

## Method
1. **Features:** temperature difference and ratio, torque × speed, torque / speed, and tool wear multiplied by torque and by speed.
2. **Split:** stratified 80/20. A second split by row order (`UDI`) checks how the model does on later data.
3. **Imbalance:** no resampling and six resamplers are compared by cross-validation on the training data. No resampling scored best.
4. **Models:** ten classifiers and a baseline, tuned by 5-fold cross-validation and ranked by cross-validation PR-AUC.
5. **Threshold:** chosen on out-of-fold training predictions to minimise cost, with a missed failure costing ten times a false alarm.

## Results
Gradient boosting was selected (cross-validation PR-AUC 0.914).

| Metric | Stratified test set (68 failures) | Later-data test set (39 failures) |
|---|---|---|
| PR-AUC | 0.905 | 0.821 |
| ROC-AUC | 0.973 | 0.972 |
| Precision (failure class) | 0.950 | 0.517 |
| Recall (failure class) | 0.838 | 0.795 |
| Decision threshold | 0.28 | 0.05 |

Performance is clearly lower on the later data, mainly in precision.

A separate LightGBM model that predicts the failure type reaches a macro F1 of 0.75. It does not detect any tool wear failures in its test set.

## Running it
```
pip install -r requirements.txt
```
Open `Predictive_Maintenance.ipynb`. It was run on Kaggle, so to run it locally change the data path in the second cell to `predictive_maintenance.csv`.

## Limitations
- The data is synthetic, so the scores do not show how the model would perform on a real machine.
- The model has not been compared with a simple rule-based baseline.
- Row order is only a stand-in for time, as the data has no timestamps.
