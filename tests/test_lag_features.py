"""Tests for lag_features.py and lag_experiment.py. ANN tests use one seed; only temporary folders are written."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lag_experiment as E  # noqa: E402
import lag_features as L  # noqa: E402
from src import data  # noqa: E402

YEAR = 2016


def _frame(rows):
    return pd.DataFrame(rows, columns=["district", "year", "yield_t_ha"])


# district A has a gap (2003, 2004); B starts late
TOY = _frame([("A", 2000, 1.0), ("A", 2001, 2.0), ("A", 2002, 3.0), ("A", 2005, 10.0), ("A", 2006, 20.0),
              ("B", 2002, 7.0), ("B", 2003, 9.0)])


def _at(df, district, year):
    return L.add_history_features(df).set_index(["district", "year"]).loc[(district, year)]


@pytest.fixture(scope="module")
def df():
    return data.load_dataset()


@pytest.fixture(scope="module")
def fold(df):
    return E.run_fold(df, YEAR, seeds=[0])


# ------------------------------------------------------------------ features
def test_lag_is_the_previous_calendar_year_not_the_previous_row():
    r = _at(TOY, "A", 2005)  # the previous ROW is 2002, but 2004 is missing
    assert r.lag1_missing == 1
    assert r.yield_lag1 == pytest.approx(2.0)  # district's earlier mean (1,2,3), not the 2002 value 3.0
    r = _at(TOY, "A", 2006)
    assert r.lag1_missing == 0 and r.yield_lag1 == 10.0


def test_partial_and_complete_windows_are_counted():
    r = _at(TOY, "A", 2005)  # 3y window 2002-04 holds one year, 5y window 2000-04 holds three
    assert (r.history_count_3, r.yield_avg3) == (1, pytest.approx(3.0))
    assert (r.history_count_5, r.yield_avg5) == (3, pytest.approx(2.0))
    r = _at(TOY, "A", 2002)
    assert (r.history_count_3, r.history_count_5, r.yield_avg3) == (2, 2, pytest.approx(1.5))
    labels = L.coverage(pd.Series([3, 1, 0]), 3).tolist()
    assert labels == ["complete", "partial", "none (fallback)"]


def test_current_year_is_excluded():
    r = _at(TOY, "A", 2006)
    assert r.yield_avg3 == pytest.approx(10.0)  # window 2003-05; the row's own 20.0 is not in it


def test_empty_window_falls_back_to_district_earlier_mean():
    toy = _frame([("A", 2000, 1.0), ("A", 2001, 3.0), ("A", 2010, 50.0), ("B", 2009, 100.0)])
    r = _at(toy, "A", 2010)
    assert (r.history_count_3, r.history_count_5) == (0, 0)
    assert r.yield_lag1 == r.yield_avg3 == r.yield_avg5 == pytest.approx(2.0)


def test_new_district_falls_back_to_all_districts_earlier_rows_only():
    r = _at(TOY, "B", 2002)  # B has no past; earlier rows are A 2000 and A 2001 only
    assert r.yield_lag1 == r.yield_avg5 == pytest.approx(1.5)
    assert r.history_count_5 == 0


def test_first_year_has_no_features_and_is_not_used(fold):
    first = _at(TOY, "A", 2000)
    assert np.isnan(first.yield_lag1) and np.isnan(first.yield_avg5)
    assert E.FIRST_YEAR == data.load_dataset().year.min() + 1


def test_districts_do_not_share_history():
    changed = TOY.copy()
    changed.loc[changed.district == "B", "yield_t_ha"] = 999.0
    a = L.add_history_features(TOY).query("district == 'A' and year > 2000")
    b = L.add_history_features(changed).query("district == 'A' and year > 2000")
    pd.testing.assert_frame_equal(a, b)


def test_future_yields_never_change_earlier_features(df):
    changed = df.copy()
    changed.loc[changed.year >= YEAR, "yield_t_ha"] = 999.0
    a, b = L.add_history_features(df), L.add_history_features(changed)
    upto = a.year <= YEAR  # including YEAR itself: its features must not see its own yields
    pd.testing.assert_frame_equal(a.loc[upto, L.HISTORY_COLUMNS], b.loc[upto, L.HISTORY_COLUMNS])
    assert not a.loc[a.year == YEAR + 1, "yield_lag1"].equals(b.loc[b.year == YEAR + 1, "yield_lag1"])


def test_matches_a_slow_row_by_row_calculation_on_the_real_data(df):
    got = L.add_history_features(df)
    for i, row in got.iterrows():
        earlier = df[df.year < row.year]
        if earlier.empty:
            assert np.isnan(row.yield_lag1)
            continue
        own = earlier[earlier.district == row.district]
        fallback = own.yield_t_ha.mean() if len(own) else earlier.yield_t_ha.mean()
        for w in L.WINDOWS:
            win = own[own.year >= row.year - w]
            assert row[f"history_count_{w}"] == len(win)
            assert row[f"yield_avg{w}"] == pytest.approx(win.yield_t_ha.mean() if len(win) else fallback)
        last = own[own.year == row.year - 1]
        assert row.lag1_missing == int(last.empty)
        assert row.yield_lag1 == pytest.approx(fallback if last.empty else last.yield_t_ha.iloc[0])


def test_duplicate_district_year_is_rejected():
    with pytest.raises(ValueError):
        L.add_history_features(pd.concat([TOY, TOY.head(1)]))


# ------------------------------------------------------------------ experiment
def test_every_experiment_and_reference_uses_the_same_test_rows(fold):
    test = fold[fold.split == "test"]
    keys = {k: tuple(sorted(zip(g.district, g.year))) for k, g in test.groupby(["experiment", "model", "seed"],
                                                                              dropna=False)}
    assert len(set(keys.values())) == 1
    assert {k[0] for k in keys} == {"reference", "A", "B", "C", "D"}


def test_references_are_the_feature_columns(df, fold):
    feats = L.add_history_features(df).query("year == @YEAR").set_index("district")
    for name, column in E.REFERENCES.items():
        got = fold[(fold.model == name) & (fold.split == "test")].set_index("district").predicted
        assert np.allclose(got, feats.loc[got.index, column])


def test_test_year_and_future_yields_do_not_change_any_prediction(df, fold):
    changed = df.copy()
    changed.loc[changed.year >= YEAR, "yield_t_ha"] = 99.0
    again = E.run_fold(changed, YEAR, seeds=[0])
    cols = ["district", "year", "experiment", "model", "split", "predicted", "val_loss"]
    pd.testing.assert_frame_equal(again[cols], fold[cols])


def test_experiment_A_with_all_rows_equals_the_rolling_origin_run(df):
    rows = E.run_fold(df, 2018, seeds=[0], experiments=["A"], first_year=int(df.year.min()))
    old = E.R.run_fold(df, 2018, seeds=[0])[0]
    new = rows[(rows.experiment == "A") & (rows.split == "test")]
    merged = old.merge(new, on=["district", "model"], suffixes=("_old", "_new"))
    assert len(merged) == len(new)
    assert np.allclose(merged.predicted_old, merged.predicted_new, atol=1e-6)


def test_feature_set_is_selected_on_validation_not_test():
    base = dict(test_year=2015, model="m", MAE=0.0, R2=0.0)
    folds = pd.DataFrame([dict(base, experiment="A", split="val", RMSE=0.1),
                          dict(base, experiment="B", split="val", RMSE=0.9),
                          dict(base, experiment="A", split="test", RMSE=0.8),
                          dict(base, experiment="B", split="test", RMSE=0.2)])
    picked = E.validation_selected(folds)
    assert picked.experiment.tolist() == ["A"] and picked.RMSE.tolist() == [0.8]


def _fingerprint():
    files = [p for d in ("models", "reports", "data") for p in (ROOT / d).rglob("*") if p.is_file()]
    return {str(p): hashlib.sha1(p.read_bytes()).hexdigest() for p in files}


def test_run_writes_only_to_its_output_folder(tmp_path):
    before = _fingerprint()
    E.main(out_dir=tmp_path, test_years=[2017, 2018], seeds=[0])
    assert _fingerprint() == before
    assert (tmp_path / "report.md").exists() and (tmp_path / "vs_references.csv").exists()
