# Model evaluation

All errors are in tonnes per hectare. RMSE and MAE: lower is better. R²: higher is better.

## 1. Multi-year (rolling-origin) results, 2012-2019

Mean ± standard deviation across eight test years. ANN rows are five-seed averages.

| Method | RMSE | MAE | R² | Source (`reports/`) |
|---|---|---|---|---|
| Residual Ridge (experiment) | 0.412 ± 0.073 | 0.323 | 0.800 | `residual/summary.csv` |
| Five-year district average | 0.418 ± 0.069 | 0.328 | 0.800 | `lag_features/summary.csv` |
| ANN with history, experiment D | 0.476 ± 0.107 | 0.383 | 0.730 | `lag_features/summary.csv` |
| Previous year's yield | 0.491 ± 0.128 | 0.360 | 0.721 | `lag_features/summary.csv` |
| District-mean baseline | 0.502 ± 0.096 | 0.412 | 0.713 | `rolling_origin/summary.csv` |
| ANN, original features | 0.512 ± 0.112 | 0.423 | 0.689 | `rolling_origin/summary.csv` |

The standard deviation shows how much results change between years. It is not a confidence interval, because the folds
share training data and districts.

Two related figures, so they are not confused:

- The original ANN scores **0.512** when trained from 1997, and **0.519** as experiment A, which trains from 1998 so that
  A to D use identical rows.
- The baseline is 0.502 when trained from 1997 and 0.501 from 1998.

## 2. Why the five-year average is the recommended benchmark

1. Its RMSE (0.418) is lower than that of every ANN tested, including the history-enhanced one (0.476).
2. The dashboard's ANN method beat it in only 1 of the 8 years; the history-enhanced ANN (experiment D) won 3 of 8.
3. It uses no training and only earlier years, and the exact years used can be shown to the user.
4. No tested model met the rule for replacing it.

**The rule, fixed before the runs:** a lower mean RMSE **and** a better result in at least 6 of 8 years.

| Against the five-year average | RMSE difference | Years won | Meets rule |
|---|---|---|---|
| ANN, original features (dashboard method) | +0.094 | 1 of 8 | No |
| ANN with history, experiment D | +0.058 | 3 of 8 | No |
| Residual ANN | +0.043 | 2 of 8 | No |
| Residual Ridge | -0.006 | 5 of 8 | **No** |

Residual Ridge's lower average comes with fewer years won than required, so it is not a confirmed improvement.

"Recommended" means the better of the methods tested on past data. It does not mean accurate for a future year or for a
particular farm.

**A naming note:** `reports/residual/` calls experiment D the "Original ANN" (0.476), meaning the ANN as it was before
residual learning. It is **not** the dashboard's ANN, which has no history features (0.512).

## 3. What did help the ANN

- Adding yield history lowered the ANN's RMSE from 0.519 (A) to 0.476 (D), better in all 8 years.
- Predicting the residual lowered it from 0.476 to 0.461 (6 of 8 years).

Both are still behind the five-year average, and neither model is deployed.

## 4. Weather inputs

| Method | With weather | Without weather |
|---|---|---|
| ANN, rolling origin | 0.512 | 0.482 |
| Linear Regression, rolling origin | 0.489 | 0.490 |

Weather inputs have not shown a clear benefit. With one weather point per district and a small dataset, this does not
show that weather is unimportant to rice.

## 5. Fixed split (test 2018-2019, 51 rows)

The dashboard's saved ANN (`reports/model_comparison.csv`):

| Method | RMSE | R² |
|---|---|---|
| Linear Regression without weather | 0.478 | 0.744 |
| District-mean baseline | 0.486 | 0.735 |
| Linear Regression | 0.489 | 0.731 |
| Saved ANN (selected seed) | 0.502 | 0.718 |
| ANN without weather | 0.509 | 0.709 |

The saved ANN's five-seed average is 0.542. It was best on the validation years (0.424) but not on the test years.

On the same 51 rows the five-year average scores RMSE 0.417 and R² 0.805. The dashboard calculates this when it runs;
it matches the experiment's predictions in `reports/lag_features/predictions.csv`.

## 6. How far to trust these results

- The 2012-2019 results were examined several times across experiments, and many comparisons were made. Treat them as
  exploratory.
- No data after 2019 exists here to confirm any method.
- Area and full-season weather of the test year are inputs, so this measures estimation after the season.
- History-based methods assume earlier yields are published in time.
