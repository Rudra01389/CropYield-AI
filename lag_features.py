"""Past-only district yield history features.

AVAILABILITY ASSUMPTION: the final yield of every earlier agricultural year is already published when the current
year is estimated (sequential one-year-ahead estimation). The dataset does not record publication dates, so this is
an assumption, not a verified fact.

For a row (district, year T) every value below uses only rows with year < T:
    yield_lag1        the district's yield in calendar year T-1
    yield_avg3 / 5    mean of the district's yields observed in calendar years T-3..T-1 / T-5..T-1
    history_count_3/5 how many years in that window were actually observed (equal to the window = complete
                      average, fewer = partial average, 0 = the value is a fallback, not a window average)
    lag1_missing      1 if year T-1 was not observed, so yield_lag1 is a fallback

FALLBACK when the value cannot be computed: the district's mean over ALL earlier years; if the district has no
earlier year, the mean of all districts' rows over all earlier years. The first year in the data has no earlier
rows at all, so its features stay NaN and the experiment does not use those rows.
"""
import numpy as np
import pandas as pd

import config as C

WINDOWS = (3, 5)
HISTORY_COLUMNS = ["yield_lag1", "lag1_missing", "yield_avg3", "history_count_3", "yield_avg5", "history_count_5"]


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df (same rows, same order) with HISTORY_COLUMNS added."""
    if df.duplicated(["district", "year"]).any():
        raise ValueError("Expected one row per district and year")
    years = range(int(df.year.min()), int(df.year.max()) + 1)
    # one row per CALENDAR year, one column per district: missing years stay NaN and districts cannot mix
    grid = df.pivot(index="year", columns="district", values=C.TARGET).reindex(years)
    past = grid.shift(1)  # from here on, row T contains nothing from year T or later

    district_earlier = past.expanding(min_periods=1).mean()
    all_earlier = pd.Series({y: df.loc[df.year < y, C.TARGET].mean() for y in years})
    fallback = district_earlier.apply(lambda col: col.fillna(all_earlier))

    tables = {"yield_lag1": past.fillna(fallback), "lag1_missing": past.isna().astype(int)}
    for w in WINDOWS:
        window = past.rolling(w, min_periods=1)
        tables[f"yield_avg{w}"] = window.mean().fillna(fallback)
        tables[f"history_count_{w}"] = past.notna().astype(int).rolling(w, min_periods=1).sum().astype(int)

    out = df.copy()
    rows = grid.index.get_indexer(df.year)
    cols = grid.columns.get_indexer(df.district)
    for name in HISTORY_COLUMNS:
        out[name] = np.asarray(tables[name])[rows, cols]
    return out


def coverage(count: pd.Series, window: int) -> pd.Series:
    """Label each average as 'complete', 'partial' or 'none (fallback)'."""
    return pd.Series(np.select([count == window, count > 0], ["complete", "partial"], "none (fallback)"),
                     index=count.index)
