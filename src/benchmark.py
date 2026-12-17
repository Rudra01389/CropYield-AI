"""The five-year district average: the dashboard's primary estimate, shown beside the ANN.

For district D and prediction year T only rows with year < T are read, never the target year or later.
It assumes each earlier year's final yield is published by the time year T is estimated.
The window is five CALENDAR years (T-5 .. T-1), the same rule as lag_features.py.
"""
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

WINDOW = 5
TARGET = "yield_t_ha"


class Benchmark(NamedTuple):
    value: Optional[float]  # None when the district has no earlier record
    kind: str               # "complete" | "partial" | "fallback" | "unavailable"
    years: tuple            # exactly the years averaged
    window: tuple           # (first, last) year of the five-year window


def five_year_average(df: pd.DataFrame, district: str, year: int) -> Benchmark:
    window = (int(year) - WINDOW, int(year) - 1)
    earlier = df[(df.district == district) & (df.year < year)].sort_values("year")
    used = earlier[earlier.year >= window[0]]
    if len(used):
        kind = "complete" if len(used) == WINDOW else "partial"
    elif len(earlier):
        used, kind = earlier, "fallback"  # nothing in the window: all older records of this district
    else:
        return Benchmark(None, "unavailable", (), window)
    return Benchmark(float(used[TARGET].mean()), kind, tuple(int(y) for y in used.year), window)


def data_ended(df: pd.DataFrame, year: int) -> bool:
    """True when the year before the prediction year is later than the data (2021 onwards for data ending 2019)."""
    return int(year) - 1 > int(df.year.max())


def year_validated(df: pd.DataFrame, year: int) -> bool:
    """False for years after the last yield record (2020 onwards): there is no actual yield to check against."""
    return int(year) <= int(df.year.max())


def format_years(years) -> str:
    """(1997, 1998, 1999, 2005) -> '1997–1999, 2005'."""
    runs = []
    for y in years:
        if runs and y == runs[-1][1] + 1:
            runs[-1][1] = y
        else:
            runs.append([y, y])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in runs)


def basis(b: Benchmark) -> str:
    """One line saying what the number is made of."""
    first, last = b.window
    if b.kind == "complete":
        return f"Complete five-year average. Years used: {format_years(b.years)}."
    if b.kind == "partial":
        return (f"Partial average: {len(b.years)} of {WINDOW} years ({first}–{last}) have records. "
                f"Years used: {format_years(b.years)}.")
    if b.kind == "fallback":
        return (f"Fallback, not a five-year average: no records in {first}–{last}. "
                f"Older years used: {format_years(b.years)}.")
    return f"Not available: this district has no records before {last + 1}."


def fixed_split_score(df: pd.DataFrame, first_year: int, last_year: int) -> dict:
    """RMSE, MAE and R² of this average on the rows of the given years (the dashboard's fixed test years)."""
    rows = df[(df.year >= first_year) & (df.year <= last_year)]
    pred = np.array([five_year_average(df, r.district, r.year).value for r in rows.itertuples()], dtype=float)
    err = pred - rows[TARGET].to_numpy()
    return dict(RMSE=float(np.sqrt((err ** 2).mean())), MAE=float(np.abs(err).mean()),
                R2=float(1 - (err ** 2).sum() / ((rows[TARGET] - rows[TARGET].mean()) ** 2).sum()), n=len(rows))
