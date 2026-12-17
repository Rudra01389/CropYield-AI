"""Build the downloadable one-row prediction report (CSV): inputs, five-year average and ANN comparison."""
import re

import pandas as pd

from src import benchmark as bm

COLUMNS = [
    "District",
    "Agricultural year",
    "Cultivated area (ha)",
    "Kharif rainfall Jun-Sep (mm)",
    "Average temperature (°C)",
    "Average relative humidity (%)",
    "Five-year average yield (tonnes/hectare)",
    "Production from five-year average (tonnes)",
    "Basis of the average (type)",
    "Historical years used (years)",
    "ANN estimate, comparison (tonnes/hectare)",
    "Production from ANN estimate (tonnes)",
    "District historical average yield (tonnes/hectare, 1997-2015)",
]


def build_report(values: dict, predicted_yield: float, historical_average: float,
                 average: bm.Benchmark, long_term_years: tuple = ()) -> pd.DataFrame:
    """values: the validated inputs (district, year, area_ha, rain_kharif_mm, temp_kharif_c, rh_kharif_pct).

    long_term_years: the years behind historical_average. If they are exactly the years behind `average`, the
    last column says so instead of repeating the number as if it were a second, independent figure."""
    area = float(values["area_ha"])  # the same area is used for both production estimates
    known = average.value is not None
    same_records = known and tuple(long_term_years) == average.years
    return pd.DataFrame([[
        str(values["district"]).title(),
        int(values["year"]),
        area,
        float(values["rain_kharif_mm"]),
        float(values["temp_kharif_c"]),
        float(values["rh_kharif_pct"]),
        round(average.value, 4) if known else "Not available",
        round(average.value * area, 1) if known else "Not available",
        average.kind,
        bm.format_years(average.years),
        round(float(predicted_yield), 4),
        round(float(predicted_yield) * area, 1),
        (f"Not a separate figure: same records and value as the average above ({bm.format_years(average.years)})"
         if same_records else round(float(historical_average), 4)),
    ]], columns=COLUMNS)


def to_csv_bytes(report: pd.DataFrame) -> bytes:
    """UTF-8 with BOM so Excel shows the degree sign correctly."""
    return report.to_csv(index=False).encode("utf-8-sig")


def file_name(values: dict) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(values["district"]).lower()).strip("_")
    return f"cropyield_prediction_{slug}_{int(values['year'])}.csv"
