"""Tests for residual_experiment.py. ANN tests use one seed; only temporary folders are written."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lag_features as L  # noqa: E402
import residual_experiment as X  # noqa: E402
from src import data  # noqa: E402

YEAR = 2016
T = "yield_t_ha"


@pytest.fixture(scope="module")
def df():
    return data.load_dataset()


@pytest.fixture(scope="module")
def fold(df):
    return X.run_fold(df, YEAR, seeds=[0])


def _model(rows, name):
    return rows[rows.model == name].reset_index(drop=True)


# ------------------------------------------------------------------ zero-correction sanity check
@pytest.mark.parametrize("year", X.R.TEST_YEARS)
def test_zero_residual_reconstructs_the_five_year_average_exactly(df, year):
    te = X.prepare_fold(df, year)[2]
    assert np.array_equal(X.reconstruct(te, np.zeros(len(te))), te.yield_avg5.to_numpy())


def test_zero_correction_metrics_equal_the_five_year_average(fold):
    assert np.array_equal(_model(fold, X.ZERO).predicted, _model(fold, X.AVERAGE).predicted)
    folds = X.score(fold)[1].set_index("model")
    for metric in X.METRICS:
        assert folds.loc[X.ZERO, metric] == folds.loc[X.AVERAGE, metric]


def test_average_matches_the_saved_reference_baseline(df):
    """Every fold, against the numbers lag_experiment.py published."""
    saved = pd.read_csv(ROOT / "reports" / "lag_features" / "fold_metrics.csv")
    saved = saved[(saved.model == "Previous 5-year average") & (saved.split == "test")].set_index("test_year")
    for year in X.R.TEST_YEARS:
        te = X.prepare_fold(df, year)[2]
        got = X.TM.metrics(te[T], X.reconstruct(te, np.zeros(len(te))))
        for metric in X.METRICS:
            assert got[metric] == pytest.approx(saved.loc[year, metric], abs=1e-5)


# ------------------------------------------------------------------ target construction and leakage
def test_target_is_actual_minus_average_and_nothing_else_changes(df):
    tr = X.prepare_fold(df, YEAR)[0]
    before = tr.copy()
    res = X.to_residual(tr)
    assert np.allclose(res[T], tr[T] - tr.yield_avg5)
    assert np.allclose(X.reconstruct(tr, res[T]), tr[T])
    pd.testing.assert_frame_equal(res.drop(columns=T), tr.drop(columns=T))
    pd.testing.assert_frame_equal(tr, before)  # the input frame is not modified


def test_history_features_come_from_original_yields(df, monkeypatch):
    calls = []

    def spy(pre, num_cols, tr, va, te, seed):
        calls.append((num_cols, tr, va))
        return dict(pred={"test": np.zeros(len(te))}, val_loss=0.0, best_epoch=1)

    monkeypatch.setattr(X.TM, "train_ann", spy)
    X.run_fold(df, YEAR, seeds=[0])
    original, residual = calls
    expected = L.add_history_features(df).set_index(["district", "year"])
    for _, tr, va in calls:
        for part in (tr, va):
            got = part.set_index(["district", "year"])
            pd.testing.assert_frame_equal(got[L.HISTORY_COLUMNS], expected.loc[got.index, L.HISTORY_COLUMNS])
    assert np.allclose(residual[1][T], original[1][T] - original[1].yield_avg5)
    assert original[1].year.max() < YEAR - 2  # training rows stay before the validation years


def test_actual_yield_is_not_an_input():
    assert T not in X.INPUTS and "production_t" not in X.INPUTS
    assert X.INPUTS == X.TM.NUM_ALL + X.E.EXPERIMENTS["D"] + X.TM.CAT


def test_test_year_and_future_yields_change_no_prediction(df, fold):
    changed = df.copy()
    changed.loc[changed.year >= YEAR, T] = 99.0
    again = X.run_fold(changed, YEAR, seeds=[0])
    cols = ["district", "model", "predicted", "baseline", "val_loss", "alpha"]
    pd.testing.assert_frame_equal(again[cols], fold[cols])
    assert (again.actual == 99.0).all()


def test_every_model_is_scored_on_the_same_test_rows(fold):
    rows = {tuple(g.district) for _, g in fold.groupby(["model", "seed"], dropna=False)}
    assert len(rows) == 1
    assert set(fold.model) == {X.AVERAGE, X.ZERO, X.ORIGINAL, X.RESIDUAL, X.RIDGE}


# ------------------------------------------------------------------ models
def test_ridge_alpha_is_the_validation_minimum(df):
    tr, va, _ = X.prepare_fold(df, YEAR)
    _, best, scores = X.select_alpha(X.to_residual(tr), X.to_residual(va))
    assert set(scores) == set(X.ALPHAS) and scores[best] == min(scores.values())


def test_plain_linear_regression_gives_the_same_result_with_or_without_residuals(df):
    """Why model D is Ridge: ordinary least squares absorbs the subtraction because yield_avg5 is an input."""
    tr, _, te = X.prepare_fold(df, YEAR)

    def fit(frame):
        pipe = Pipeline([("pre", X.TM.make_preprocessor(X.NUM)), ("lr", LinearRegression())])
        return pipe.fit(frame[X.INPUTS], frame[T]).predict(te[X.INPUTS])

    assert np.allclose(fit(tr), X.reconstruct(te, fit(X.to_residual(tr))), atol=1e-6)


def test_original_ann_reproduces_the_saved_experiment(fold):
    saved = pd.read_csv(ROOT / "reports" / "lag_features" / "predictions.csv")
    saved = saved[(saved.test_year == YEAR) & (saved.split == "test") & (saved.experiment == "D")
                  & (saved.model == "ANN (all features)") & (saved.seed == 0)].set_index("district")
    got = _model(fold, X.ORIGINAL).set_index("district").predicted
    assert (got - saved.loc[got.index, "predicted"]).abs().max() < 0.02  # ANN training varies across machines


def test_ann_seed_average_and_validation_selected_seed():
    base = dict(test_year=2015, district=["a", "b"], actual=[1.0, 3.0], baseline=0.0, best_epoch=1, alpha=np.nan,
                model=X.RESIDUAL)
    rows = pd.concat([pd.DataFrame(dict(base, seed=0, val_loss=0.1, predicted=[2.0, 4.0])),
                      pd.DataFrame(dict(base, seed=1, val_loss=0.9, predicted=[1.0, 3.0]))])
    folds = X.score(rows)[1].set_index("model")
    assert folds.loc[X.RESIDUAL, "RMSE"] == pytest.approx(0.5)
    assert folds.loc[f"{X.RESIDUAL} (val-selected seed)", "RMSE"] == pytest.approx(1.0)


def _fingerprint():
    files = [p for d in ("models", "reports", "data") for p in (ROOT / d).rglob("*") if p.is_file()]
    return {str(p): hashlib.sha1(p.read_bytes()).hexdigest() for p in files}


def test_run_writes_only_to_its_output_folder(tmp_path):
    before = _fingerprint()
    X.main(out_dir=tmp_path, test_years=[2018], seeds=[0])
    assert _fingerprint() == before
    assert (tmp_path / "report.md").exists() and (tmp_path / "ridge_alpha.csv").exists()
