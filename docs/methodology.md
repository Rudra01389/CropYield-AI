# Methodology

## 1. Agricultural data

**Input:** `data/India Agriculture Crop Production.csv` (345,407 rows, all India, all crops), supplied by the project
team. The file does not record its original publisher.

`preprocess.py` does the following (counts are in `reports/preprocessing_log.md` and `reports/data_quality_report.md`):

| Step | Result |
|---|---|
| Keep Maharashtra, then rice, then Kharif | 17,922 → 874 → 646 rows |
| Convert crop year `YYYY-YY` to its start year | `2019-20` becomes 2019 (an assumption: the standard Indian convention) |
| Check reported yield against production ÷ area | 0 mismatches in 643 rows with production |
| Exclude rows with missing production | 3 rows |
| Exclude yield above 10 t/ha | 1 row |
| Flag, but keep, areas under 1,000 ha | 97 rows |
| Screen for within-district outliers | 14 rows flagged, all kept |

The result is **642 rows, 34 districts, 1997-2019**. Nothing is imputed or edited.

## 2. Weather data

1. `fetch_coordinates.py` gets one representative point per district from OpenStreetMap Nominatim.
2. `fetch_weather.py` downloads daily values for each point from the NASA POWER API (MERRA-2 reanalysis, not rain-gauge
   data) for 1997-2020: rainfall (`PRECTOTCORR`), temperature at 2 m (`T2M`) and relative humidity at 2 m (`RH2M`).
3. The fill value -999 becomes "missing". Nothing is interpolated.
4. `preprocess.py` aggregates June-September: rainfall total, mean temperature, mean humidity. A season with less than
   90% valid days is left missing (none occurred).
5. Weather is joined to the crop rows on district and start year, one to one. All 642 rows matched.

## 3. Features and target of the original ANN

| Feature | Meaning | Treatment |
|---|---|---|
| `district` | District name | One-hot encoded (34 columns) |
| `year` | Crop start year | Standardised |
| `area_ha` | Kharif rice area (ha) | Standardised |
| `rain_kharif_mm` | June-September rainfall (mm) | Standardised |
| `temp_kharif_c` | June-September mean temperature (°C) | Standardised |
| `rh_kharif_pct` | June-September mean relative humidity (%) | Standardised |

**Target:** `yield_t_ha`, in tonnes per hectare. It is not scaled, so the network output is directly in t/ha.
Production is never an input, because yield is calculated from it.

`StandardScaler` and `OneHotEncoder(handle_unknown="ignore")` are fitted on training rows only.

## 4. ANN architecture and training

From `train_models.py` and `models/model_metadata.json`:

- 39 inputs → Dense 64 (ReLU) → Dense 32 (ReLU) → 1 (linear); 4,673 parameters.
- Adam (learning rate 0.001), mean squared error, batch size 32, up to 500 epochs.
- Early stopping on validation loss with patience 30, restoring the best weights.
- Seeds 0-4. The saved model is the seed with the lowest **validation** loss (seed 0; best epoch 14).
- Split by year: training 1997-2015 (540 rows), validation 2016-2017 (51), test 2018-2019 (51).

**This saved model (`models/ann_model.keras`) is the one the dashboard uses.** It has no yield-history features.

## 5. Five-year average benchmark (`src/benchmark.py`)

For district D and year T, average D's yields in the calendar years T-5 to T-1. Only years before T are ever read.

| Case | Rule | Dashboard label |
|---|---|---|
| Complete | All five years recorded | Recommended benchmark* |
| Partial | Some of the five recorded | Recommended benchmark* |
| Fallback | None of the five; average all older records of the district | Fallback estimate |
| Unavailable | No earlier record | Not available (no number is shown) |

\*Only for years up to 2019. Later years are labelled "not validated for this year".

The window is five calendar years, not the last five records. The method assumes each earlier year's yield is published
before year T is estimated. The dataset cannot confirm this.

When a fallback uses exactly the same records as the district's 1997-2015 average, the two are one number. The dashboard
and CSV report say so instead of showing it twice.

## 6. Rolling-origin evaluation (`rolling_origin.py`)

A single split tests only two years. Rolling origin repeats the split for each test year T from 2012 to 2019:

| Part | Years | Used for |
|---|---|---|
| Training | 1997 to T-3 | Fitting scalers, encoder and weights |
| Validation | T-2 and T-1 | ANN early stopping and seed choice |
| Test | T | Scoring only |

Rows after year T are dropped before anything else happens. Each ANN is trained with five seeds. The reported "seed
average" is the mean of the five seeds' scores, so one lucky seed cannot represent the method.

## 7. Lag-feature experiments (`lag_features.py`, `lag_experiment.py`)

The same folds, seeds and network settings, with yield history added step by step:

| Experiment | Features |
|---|---|
| A | Original features |
| B | A + previous year's yield and a "missing" flag |
| C | B + three-year average and history count |
| D | C + five-year average and history count |

History is aligned by calendar year and uses only earlier years. If a window is empty, the district's earlier mean is
used, or the all-district earlier mean. All four experiments train from 1998, because 1997 has no history.

## 8. Residual-learning experiment (`residual_experiment.py`)

`prediction = five-year average + predicted residual`, where the residual is actual yield minus that average.

- **Residual ANN:** the inputs, layers and training of experiment D, predicting the residual.
- **Residual Ridge:** Ridge regression; its strength is chosen in each fold on validation RMSE.
- **Check:** setting every residual to zero reproduces the five-year average exactly.

## 9. What is and is not deployed

| Method | Used by the dashboard for estimates? |
|---|---|
| Saved ANN (original features) | Yes, as the secondary comparison |
| Five-year district average | Yes, as the benchmark |
| History-enhanced ANN (experiment D) | **No** |
| Residual ANN, Residual Ridge | **No** |

The experiments save reports only. The Model Performance page displays some of their results.

## A known extrapolation case: Jalna

With default inputs for 2019 the dashboard's ANN estimates **1.31 t/ha**. Every Jalna record is below 0.7 t/ha.
Jalna has records for 1997-2004 and 2019 only; the 2019 record (0.18 t/ha) covers just 11 ha.

What was checked:

- The live pipeline matched the saved predictions on all 642 rows, to rounding.
- Scaling, district encoding and feature order are correct, and the output needs no conversion.
- Keeping Jalna's actual 2019 inputs and changing only the year raised the estimate from 0.37 (2004) to 1.17 (2019).
  Changing only the area had little effect.

**Likely explanation, not a proven cause:** the network learned a general upward trend over the years and applies it to
Jalna, where it has no training data after 2004. The year test supports this but does not prove it. The prediction was
left as it is, not capped or adjusted.
