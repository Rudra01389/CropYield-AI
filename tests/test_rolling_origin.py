"""Tests for rolling_origin.py. ANN tests use one seed to stay fast; nothing under models/ or reports/ is written."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rolling_origin as R  # noqa: E402
from src import data  # noqa: E402

YEAR = 2016  # a middle fold, so there are future rows to tamper with


@pytest.fixture(scope="module")
def df():
    return data.load_dataset()


@pytest.fixture(scope="module")
def fold(df):
    return R.run_fold(df, YEAR, seeds=[0])[0]


@pytest.mark.parametrize("year", R.TEST_YEARS)
def test_split_is_strictly_chronological(df, year):
    tr, va, te = R.split_fold(df, year)
    assert tr.year.max() < va.year.min() and va.year.max() < te.year.min()
    assert sorted(va.year.unique()) == [year - 2, year - 1]
    assert list(te.year.unique()) == [year]
    assert len(tr) + len(va) + len(te) == (df.year <= year).sum()


def test_each_test_year_is_used_once():
    assert R.TEST_YEARS == sorted(set(R.TEST_YEARS))


def test_empty_split_is_rejected(df):
    with pytest.raises(ValueError):
        R.split_fold(df, int(df.year.min()) + 1)


def test_rows_after_the_test_year_have_no_effect(df, fold):
    changed = df.copy()
    future = changed.year > YEAR
    changed.loc[future, ["yield_t_ha", "area_ha", "rain_kharif_mm"]] = 1e6
    pd.testing.assert_frame_equal(R.run_fold(changed, YEAR, seeds=[0])[0], fold)


def test_test_year_yields_influence_nothing(df, fold):
    """Changing the answers must change only the 'actual' column: not predictions, early stopping or val loss."""
    changed = df.copy()
    changed.loc[changed.year == YEAR, "yield_t_ha"] = 99.0
    again = R.run_fold(changed, YEAR, seeds=[0])[0]
    cols = ["district", "model", "predicted", "val_loss", "best_epoch"]
    pd.testing.assert_frame_equal(again[cols], fold[cols])
    assert (again.actual == 99.0).all()


def test_scaler_and_encoder_are_fitted_on_training_rows_only(df, monkeypatch):
    fitted = []

    def spy(pre, num_cols, tr, va, te, seed):
        fitted.append((pre, num_cols))
        return dict(pred={"test": np.zeros(len(te))}, val_loss=0.0, best_epoch=1)

    monkeypatch.setattr(R.TM, "train_ann", spy)
    year = 2014  # PALGHAR first appears in this test year
    R.run_fold(df, year, seeds=[0])
    tr = R.split_fold(df, year)[0]
    assert len(fitted) == 2
    for pre, num_cols in fitted:
        assert np.allclose(pre.named_transformers_["num"].mean_, tr[num_cols].mean())
        assert pre.named_transformers_["num"].n_samples_seen_ == len(tr)
        categories = set(pre.named_transformers_["cat"].categories_[0])
        assert categories == set(tr.district) and "PALGHAR" not in categories


def test_fold_2018_matches_the_fixed_split_results(df):
    """Fold 2018 has the same train (1997-2015) and validation (2016-17) years as train_models.py."""
    rows = R.run_fold(df, 2018, seeds=[0])[0]
    saved = data.load_predictions().query("year == 2018").set_index("district")
    for model, col in [("District-mean baseline", "pred_district_mean_baseline"),
                       ("Linear Regression", "pred_linear_regression"),
                       ("Linear Regression (no weather)", "pred_linear_regression_no_weather"),
                       ("ANN (all features)", "pred_ann_all_features")]:  # saved full ANN is seed 0
        got = rows[rows.model == model].set_index("district").predicted
        tolerance = 0.02 if model.startswith("ANN") else 1e-3  # ANN training varies slightly across machines
        assert (got - saved.loc[got.index, col]).abs().max() < tolerance, model


def _rows(model, seed, val_loss, predicted):
    return pd.DataFrame(dict(district=["A", "B"], year=2015, actual=[1.0, 3.0], model=model, seed=seed,
                             val_loss=val_loss, best_epoch=1, predicted=predicted))


def test_seed_selection_uses_validation_loss_not_test_error():
    rows = pd.concat([_rows("ANN (all features)", 0, 0.1, [2.0, 4.0]),   # best validation, test error 1.0
                      _rows("ANN (all features)", 1, 0.9, [1.0, 3.0])])  # perfect on test
    folds = R.score(rows)[1].set_index("model")
    assert folds.loc["ANN (all features), val-selected", "RMSE"] == pytest.approx(1.0)
    assert folds.loc["ANN (all features), seed average", "RMSE"] == pytest.approx(0.5)


def test_summary_mean_std_and_baseline_comparison():
    folds = pd.DataFrame(dict(test_year=[2012, 2013] * 2, model=[R.BASELINE] * 2 + ["Linear Regression"] * 2,
                              MAE=[0.1, 0.3, 0.2, 0.2], RMSE=[0.4, 0.6, 0.3, 0.8], R2=[0.5, 0.7, 0.6, 0.6]))
    s = R.summarise(folds).set_index("model")
    assert s.loc[R.BASELINE, "RMSE_mean"] == pytest.approx(0.5)
    assert s.loc[R.BASELINE, "RMSE_std"] == pytest.approx(np.std([0.4, 0.6], ddof=1))
    assert s.loc["Linear Regression", "RMSE_diff_vs_baseline"] == pytest.approx(0.05)
    assert s.loc["Linear Regression", "folds_beating_baseline"] == 1


def _fingerprint():
    files = [p for d in ("models", "reports", "data") for p in (ROOT / d).rglob("*") if p.is_file()]
    return {str(p): hashlib.sha1(p.read_bytes()).hexdigest() for p in files}


def test_run_writes_only_to_its_output_folder(tmp_path):
    before = _fingerprint()
    R.main(out_dir=tmp_path, test_years=[2018], seeds=[0])
    assert _fingerprint() == before
    assert {p.name for p in tmp_path.iterdir()} == {"predictions.csv", "seed_metrics.csv", "fold_metrics.csv",
                                                    "summary.csv", "report.md"}
