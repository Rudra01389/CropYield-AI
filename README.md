# CropYield AI: District-Level Kharif Rice Yield Estimation for Maharashtra

A Soft Computing mini project that estimates Kharif (monsoon-season) rice yield, in tonnes per hectare, for districts of
Maharashtra. It includes a data pipeline, an Artificial Neural Network (ANN), simple reference methods, a time-ordered
evaluation and a Streamlit dashboard.

> **Main finding:** a simple five-year district average was more accurate than the ANN. Over eight test years (2012-2019)
> its RMSE was **0.418 t/ha**, against **0.512 t/ha** for the ANN method used in the dashboard. The dashboard therefore
> shows the average as the recommended benchmark and the ANN as a secondary comparison.

This is an academic prototype. It must not be used for farming, insurance or policy decisions.

## Problem statement and objectives

Design an ANN that estimates the yield of one crop (Kharif rice) from weather conditions for selected areas (districts of
Maharashtra), and compare it fairly with simpler methods.

1. Build a clean district-year dataset of Kharif rice area, production and yield.
2. Join June-September weather for each district from a public source.
3. Train an ANN and test it on years later than its training data.
4. Compare it with simple baselines and check whether weather inputs help.
5. Provide a web dashboard for estimates and exploration.

## Scope

| | |
|---|---|
| Crop and season | Rice, Kharif |
| Area | Maharashtra, district level (34 districts) |
| Years | Crop years 1997-98 to 2019-20 (shown as 1997-2019) |
| Records | 642 district-year rows |
| Output | Estimated yield (t/ha) and production (yield × area) |

Out of scope: individual-farm prediction, pre-harvest forecasting, other crops and other states.

## Dashboard features

Sign-in is a one-click demonstration account (**Continue as Demo Farmer**). It is not secure authentication.

| Page | What it shows |
|---|---|
| **Dashboard** | Farmer profile, dataset summary, latest-season snapshot, test R² gauge, yield trend, district map and averages, rainfall against yield, highest and lowest districts |
| **Predict Yield** | Five-year average and ANN estimate, production for the chosen area, a separate figure for the farmer's landholding, a district history chart, input explanations, permutation importance, CSV report |
| **Data & Trends** | Dataset overview, yield trends with district overlays, district comparison, yield map, weather charts |
| **Model Performance** | Fixed-split metrics, multi-year test table, actual against predicted, training curves, seed variability |

How the Predict Yield page labels its numbers:

- **Recommended benchmark** (green): a complete or partial five-year average for a year up to 2019.
- **Fallback estimate** (amber): no records in the previous five years, so older years of that district are averaged.
- **Not validated for this year** (amber): years after 2019, where there is no actual yield to compare with.
- **Benchmark not available**: the district has no earlier record.

Charts leave a gap where a district has no record; missing years are never filled in.

## Model evaluation results

Rolling-origin test: each year from 2012 to 2019 is estimated by a model that never saw that year or any later one.
Values are the mean ± standard deviation across the eight years.

| Method | RMSE (t/ha) | In the dashboard? |
|---|---|---|
| Residual Ridge on top of the average | 0.412 ± 0.073 | No (experiment) |
| **Five-year district average** | **0.418 ± 0.069** | **Yes, benchmark** |
| ANN with yield-history features | 0.476 ± 0.107 | No (experiment) |
| District-mean baseline | 0.502 ± 0.096 | Reference only |
| ANN, original features | 0.512 ± 0.112 | Same method as the dashboard ANN |

Residual Ridge has the lowest mean RMSE, but it beat the five-year average in only 5 of 8 years. The rule fixed before the
run required at least 6, so it is **not** counted as an improvement.

On the fixed 2018-2019 test set the saved ANN scored RMSE 0.502, against 0.486 for the district-mean baseline and 0.489
for Linear Regression. Details: [docs/evaluation.md](docs/evaluation.md).

## Data sources

| Data | Source |
|---|---|
| Rice area, production, yield | `data/India Agriculture Crop Production.csv`, supplied by the project team. The file does not record its original publisher. |
| Daily weather | [NASA POWER](https://power.larc.nasa.gov/) daily point API (MERRA-2 reanalysis) |
| District points and outlines | OpenStreetMap through Nominatim (ODbL) |

## Technologies

Python 3.13, pandas, NumPy, scikit-learn, TensorFlow/Keras, Streamlit, Altair, Matplotlib, Seaborn, joblib, requests,
python-dotenv, pytest. Exact versions are in `requirements.txt`; the full environment is in `requirements-lock.txt`.

## Architecture and workflow

```mermaid
flowchart LR
    CROP[Crop CSV] --> PRE[preprocess.py]
    OSM[OpenStreetMap<br>fetch_coordinates.py] --> WX[NASA POWER<br>fetch_weather.py]
    OSM --> MAP[fetch_boundaries.py<br>district outlines]
    WX --> PRE
    PRE --> DS[(ann_ready_dataset.csv)]
    DS --> TRAIN[train_models.py<br>fixed split]
    DS --> EXP[rolling_origin.py<br>lag_experiment.py<br>residual_experiment.py]
    TRAIN --> MODELS[(models/)]
    TRAIN --> REP[(reports/)]
    EXP --> REP
    MODELS --> APP[Streamlit dashboard<br>app.py + src/]
    DS --> APP
    REP --> APP
    MAP --> APP
```

The experiments only write reports. They save no model, so nothing they train is used for dashboard estimates.

The ANN is `39 inputs → Dense 64 (ReLU) → Dense 32 (ReLU) → 1 (linear)`, with 4,673 parameters. See
[docs/methodology.md](docs/methodology.md). Older diagrams of the original pipeline are in `reports/diagrams/`.

## Project structure

| Path | Responsibility |
|---|---|
| `app.py` | Dashboard pages and layout |
| `src/predictor.py` | Loads the saved ANN and preprocessor, validates inputs, predicts |
| `src/benchmark.py` | Five-year district average, its fallback and its labels |
| `src/data.py` | Loads the dataset, saved reports and map outlines |
| `src/charts.py` | Shared charts and the district map |
| `src/report.py` | One-row CSV prediction report |
| `src/interpret.py` | Permutation importance |
| `src/auth.py`, `src/login.py`, `auth_config.py` | Demonstration login |
| `src/ui.py`, `src/style.css`, `.streamlit/config.toml` | Appearance |
| `config.py` | Shared paths, filters and data-quality settings |
| `fetch_coordinates.py`, `fetch_weather.py`, `fetch_boundaries.py` | Downloads |
| `preprocess.py`, `eda.py` | Cleaning, merging, exploratory plots |
| `train_models.py` | District-mean baseline, Linear Regression and ANN on the fixed split |
| `rolling_origin.py` | Eight-year rolling-origin evaluation |
| `lag_features.py`, `lag_experiment.py` | Yield-history features and experiments A-D |
| `residual_experiment.py` | Residual learning on the five-year average |
| `make_diagrams.py` | Draws the diagrams in `reports/diagrams/` |
| `data/` | Input CSVs, downloads (`raw/`), processed datasets (`processed/`) |
| `models/` | Saved ANNs, preprocessors, Linear Regression, metadata |
| `reports/` | Data-quality and evaluation outputs; `rolling_origin/`, `lag_features/`, `residual/` |
| `tests/` | `test_project.py`, `test_login.py`, `test_benchmark.py`, `test_rolling_origin.py`, `test_lag_features.py`, `test_residual_experiment.py` |
| `docs/` | Methodology and evaluation notes |

## Setup

Use Python 3.13 (recorded in `.python-version`; the saved models were built with it).

**macOS / Linux**

```bash
cd path/to/project            # the folder that contains app.py
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (not tested)**

```bat
cd path\to\project
py -3.13 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

For the exact full environment, install `requirements-lock.txt` instead.

### Environment variables

The dashboard and tests need none. Only `fetch_coordinates.py` and `fetch_boundaries.py` need `CONTACT_EMAIL`, because
OpenStreetMap's Nominatim service asks clients to identify themselves.

```bash
cp .env.example .env          # then set CONTACT_EMAIL to your own address
```

`.env` is listed in `.gitignore`. A variable already set in the shell takes priority over the file.

## Run the dashboard

```bash
streamlit run app.py
```

Open http://localhost:8501 and press **Continue as Demo Farmer**. The app uses the saved model and does not retrain.

## Run the tests

```bash
python -m pytest -q           # 148 tests; several minutes, because some train small ANNs
```

## Rebuild the data, models and experiments (optional)

These commands **overwrite** files in `data/`, `models/` or `reports/`. They are not needed to run the app.

```bash
python fetch_coordinates.py   # needs CONTACT_EMAIL and internet
python fetch_weather.py       # needs internet; cached per district
python preprocess.py
python eda.py
python train_models.py        # retrains and replaces the saved ANN
python fetch_boundaries.py    # needs CONTACT_EMAIL and internet
python rolling_origin.py
python lag_experiment.py
python residual_experiment.py
python make_diagrams.py
```

## Limitations and assumptions

- **Data ends in 2019.** Estimates for later years have not been compared with any actual yield.
- **Post-season estimate, not a forecast.** The weather inputs cover the full June-September season.
- **Yield publication timing is unknown.** The five-year average assumes earlier years' yields are available when an
  estimate is made. The dataset has no publication dates, so this is not verified.
- **District-level only.** A "farm" figure is the district yield multiplied by your area. Its accuracy for any individual
  farm has not been tested.
- **Weather has not shown a clear benefit.** Over 2012-2019 the ANN without weather inputs did better (0.482) than with
  them (0.512).
- **The benchmark can fall back** to older years when the previous five have no records. This is weaker than a true
  five-year average.
- **The ANN can extrapolate badly.** For Jalna 2019 the dashboard shows 1.31 t/ha, while every Jalna record is below
  0.7 t/ha ([details](docs/methodology.md#a-known-extrapolation-case-jalna)).
- **Small dataset.** 642 rows; some districts have very few records (Akola has 2); four district pairs share one weather
  grid cell; small-area rows have coarsely rounded yields.
- **No soil, irrigation, fertiliser or variety data.** Correlation here does not show causation.
- **Testing gaps.** Safari and real mobile devices have not been tested. Narrow layouts were checked only in desktop
  Chrome with a resized window.

## Future scope

- Newer yield records, to validate years after 2019.
- District-averaged or gauge-based rainfall, and soil, irrigation and sowing-date data.
- Growth-stage weather features for a real in-season forecast.
- Regularised and tree-based models, tested on years not yet examined.
- Prediction intervals, and other crops or states.

## Further reading

- [docs/methodology.md](docs/methodology.md): data, features, model, benchmark and experiments
- [docs/evaluation.md](docs/evaluation.md): results and how to interpret them
- [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md): course report
