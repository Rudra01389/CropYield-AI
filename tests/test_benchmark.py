"""Tests for the five-year average benchmark (src/benchmark.py) and how the dashboard shows it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lag_features as L  # noqa: E402
from src import benchmark as B  # noqa: E402
from src import data, report  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return data.load_dataset()


def _frame(*rows):
    return pd.DataFrame(rows, columns=["district", "year", "yield_t_ha"])


# ------------------------------------------------------------------ calculation
def test_complete_partial_fallback_and_unavailable():
    toy = _frame(*[("A", y, float(y - 2000)) for y in range(2000, 2008)], ("B", 2005, 4.0), ("C", 1990, 9.0))
    b = B.five_year_average(toy, "A", 2007)
    assert (b.kind, b.years, b.value) == ("complete", (2002, 2003, 2004, 2005, 2006), 4.0)
    b = B.five_year_average(toy, "B", 2007)
    assert (b.kind, b.years, b.value) == ("partial", (2005,), 4.0)
    b = B.five_year_average(toy, "C", 2007)
    assert (b.kind, b.years, b.value) == ("fallback", (1990,), 9.0)
    for district, year in [("A", 2000), ("NOWHERE", 2007)]:
        b = B.five_year_average(toy, district, year)
        assert (b.kind, b.years, b.value) == ("unavailable", (), None)


def test_window_is_calendar_years_not_the_last_five_records():
    toy = _frame(("A", 2000, 1.0), ("A", 2001, 1.0), ("A", 2009, 5.0))
    b = B.five_year_average(toy, "A", 2010)
    assert (b.kind, b.years, b.value) == ("partial", (2009,), 5.0)


def test_target_and_later_years_are_never_used(df):
    for year in [2005, 2012, 2019]:
        changed = df.copy()
        changed.loc[changed.year >= year, "yield_t_ha"] = 999.0
        for district in df.district.unique():
            a, b = B.five_year_average(df, district, year), B.five_year_average(changed, district, year)
            assert a == b
            assert all(y < year for y in a.years)


def test_agrees_with_the_experiment_features_on_every_row(df):
    feats = L.add_history_features(df)
    for r in feats.itertuples():
        b = B.five_year_average(df, r.district, r.year)
        if r.history_count_5 > 0:
            assert b.value == pytest.approx(r.yield_avg5) and len(b.years) == r.history_count_5
            assert b.kind == ("complete" if r.history_count_5 == 5 else "partial")
        elif b.value is not None:  # district fallback; the dashboard has no all-district fallback
            assert b.kind == "fallback" and b.value == pytest.approx(r.yield_avg5)


def test_data_end_warning_starts_in_2021(df):
    assert not B.data_ended(df, 2019) and not B.data_ended(df, 2020)
    assert B.data_ended(df, 2021) and B.data_ended(df, 2035)


def test_years_are_listed_exactly():
    assert B.format_years((1997, 1998, 1999, 2005)) == "1997–1999, 2005"
    assert B.format_years((2018,)) == "2018" and B.format_years(()) == ""


def test_fixed_test_score_matches_the_experiment(df):
    got = B.fixed_split_score(df, 2018, 2019)
    saved = pd.read_csv(ROOT / "reports" / "lag_features" / "predictions.csv")
    saved = saved[(saved.model == "Previous 5-year average") & (saved.split == "test") & (saved.test_year >= 2018)]
    assert got["n"] == len(saved) == 51
    assert got["RMSE"] == pytest.approx(np.sqrt(((saved.predicted - saved.actual) ** 2).mean()), abs=1e-4)


def test_multi_year_table_comes_from_the_saved_reports():
    table = data.load_multi_year_test().set_index("method")
    average = table.loc["Five-year district average (benchmark)"]
    ridge = table.loc["Residual Ridge (experiment)"]
    saved = pd.read_csv(ROOT / "reports" / "residual" / "vs_average.csv").set_index("model")
    assert ridge.years_beating_average == saved.loc["D: Residual Ridge", "folds_won"]
    assert average.years_beating_average == 0 and (table.years == 8).all()
    assert table.loc["ANN, same method as this dashboard", "RMSE"] > average.RMSE


def test_missing_reports_are_handled(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    assert data.load_multi_year_test() is None


@pytest.mark.parametrize("district,year,kind", [("PUNE", 2019, "complete"), ("PALGHAR", 2016, "partial"),
                                                ("JALNA", 2019, "fallback"), ("PUNE", 1997, "unavailable")])
def test_report_uses_one_area_for_both_productions(df, district, year, kind):
    values = dict(district=district, year=year, area_ha=1234.0, rain_kharif_mm=800.0, temp_kharif_c=26.0,
                  rh_kharif_pct=80.0)
    average = B.five_year_average(df, district, year)
    row = report.build_report(values, 1.5, 1.0, average).iloc[0]
    assert row["Basis of the average (type)"] == kind
    assert row["Historical years used (years)"] == B.format_years(average.years)
    assert row["Production from ANN estimate (tonnes)"] == pytest.approx(1.5 * 1234.0)
    if average.value is None:
        assert row["Production from five-year average (tonnes)"] == "Not available"
    else:
        assert row["Production from five-year average (tonnes)"] == pytest.approx(average.value * 1234.0, abs=0.1)


# ------------------------------------------------------------------ dashboard
def _predict(district="PUNE", year=None, area=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    at.button(key="demo_login").click().run()
    at.sidebar.radio[0].set_value("Predict Yield").run()
    at.selectbox[0].set_value(district).run()
    for label, value in [("Agricultural year", year), ("Cultivated area", area)]:
        if value is not None:
            next(n for n in at.number_input if n.label.startswith(label)).set_value(value)
    at.button[0].click().run()
    assert not at.exception and not at.error
    return at


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def _text(at):
    return " ".join(e.value for e in [*at.markdown, *at.caption])


def test_average_is_primary_and_both_use_the_chosen_area(df):
    at = _predict(area=1000.0)
    labels = [m.label for m in at.metric]
    assert labels.index("Five-year average") < labels.index("ANN estimate (comparison)")
    assert "Predicted rice yield" not in labels
    m, average = _metrics(at), B.five_year_average(df, "PUNE", 2019)
    assert m["Five-year average"] == f"{average.value:.2f} t/ha"
    assert m["Estimated production"] == f"{average.value * 1000:,.0f} t"
    ann = float(m["ANN estimate (comparison)"].split()[0])
    assert float(m["ANN production"].split()[0].replace(",", "")) == pytest.approx(ann * 1000, abs=5)
    assert "Both production figures use 1,000.0 ha" in _text(at)
    assert "Years used: 2014–2018" in _text(at) and "Complete five-year average" in _text(at)
    assert not any("records end in" in w.value for w in at.warning)


@pytest.mark.parametrize("district,year,expected", [("PALGHAR", 2016, "Partial average: 2 of 5 years"),
                                                    ("JALNA", 2019, "Fallback, not a five-year average")])
def test_partial_and_fallback_are_labelled(district, year, expected):
    at = _predict(district, year)
    assert expected in _text(at)
    assert ("Older-years average" in _metrics(at)) == expected.startswith("Fallback")


def test_unavailable_average_is_not_replaced_by_a_number():
    m = _metrics(_predict("PUNE", 1997))
    assert m["Five-year average"] == "Not available" == m["Estimated production"]
    assert m["ANN estimate (comparison)"].endswith("t/ha")


def test_warning_from_2021():
    assert not any("records end in" in w.value for w in _predict(year=2020).warning)
    assert any("records end in 2019" in w.value for w in _predict(year=2021).warning)


def test_performance_page_shows_the_multi_year_test():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    at.button(key="demo_login").click().run()
    at.sidebar.radio[0].set_value("Model Performance").run()
    assert not at.exception and not at.error
    assert "Benchmark: the five-year district average" in _text(at)
    assert any("Years beating the average" in d.value.columns for d in at.dataframe)


@pytest.mark.parametrize("district,year,tag", [("PUNE", 2019, "Recommended benchmark"),
                                               ("JALNA", 2019, "Fallback estimate"),
                                               ("PUNE", 2020, "not validated for this year"),
                                               ("PUNE", 2021, "not validated for this year"),
                                               ("PUNE", 1997, "Benchmark not available")])
def test_recommended_tag_only_when_the_average_is_the_tested_benchmark(district, year, tag):
    text = _text(_predict(district, year))
    assert tag in text
    assert ("Recommended benchmark" in text) == (tag == "Recommended benchmark")
    assert "calculated separately using your 2.5 ha landholding" in text


# ------------------------------------------------------------------ chart gaps, warnings, labels
def test_line_segments_break_at_missing_years_without_adding_rows(df):
    from src.charts import with_segments
    jalna = df[df.district == "JALNA"]
    out = with_segments(jalna)
    assert [sorted(g.year) for _, g in out.groupby("segment")] == [list(range(1997, 2005)), [2019]]
    pd.testing.assert_frame_equal(out.drop(columns="segment"), jalna.sort_values("year"))
    both = with_segments(df[df.district.isin(["JALNA", "PUNE"])], "district")
    for _, g in both.groupby("segment"):  # a segment never spans two districts or a gap
        assert g.district.nunique() == 1 and (g.year.diff().dropna() == 1).all()
    assert both.segment.nunique() == 3


def test_one_combined_warning_beyond_the_data():
    text = [w.value for w in _predict(year=2021).warning]
    assert len([w for w in text if "2021" in w]) == 1
    assert not any("outside the range" in w and "Agricultural year" in w for w in text)
    assert any("Agricultural year" in w.value for w in _predict(year=2020).warning)


@pytest.mark.parametrize("district,duplicate", [("JALNA", True), ("PUNE", False)])
def test_long_term_figure_is_not_shown_twice(district, duplicate):
    at = _predict(district, 2019)
    assert any("long-term average" in label for label in _metrics(at)) != duplicate
    assert ("No separate long-term figure" in _text(at)) == duplicate
    assert ("A break in the green line" in _text(at)) == duplicate  # Pune has no missing years


@pytest.mark.parametrize("year,validated", [(2019, True), (2020, False), (2021, False)])
def test_green_recommendation_only_for_validated_years(year, validated):
    text = _text(_predict("PUNE", year))  # the callout and the tag are both markdown
    assert ("Use the average first" in text) == validated
    assert ("Recommended benchmark" in text) == validated
    assert ("Not validated for this year" in text) != validated


@pytest.mark.parametrize("district,year,same", [("JALNA", 2019, True), ("PUNE", 2019, False)])
def test_report_does_not_repeat_the_same_average_as_a_second_figure(df, district, year, same):
    values = dict(district=district, year=year, area_ha=700.0, rain_kharif_mm=600.0, temp_kharif_c=26.0,
                  rh_kharif_pct=75.0)
    rows = df[(df.district == district) & (df.year <= 2015)]
    years, long_term = tuple(int(y) for y in sorted(rows.year)), float(rows.yield_t_ha.mean())
    average = B.five_year_average(df, district, year)
    row = report.build_report(values, 1.5, long_term, average, years).iloc[0]
    last = row["District historical average yield (tonnes/hectare, 1997-2015)"]
    assert row["Five-year average yield (tonnes/hectare)"] == round(average.value, 4)
    assert row["ANN estimate, comparison (tonnes/hectare)"] == 1.5
    if same:
        assert str(last).startswith("Not a separate figure") and "1997–2004" in last
    else:
        assert last == round(long_term, 4)
