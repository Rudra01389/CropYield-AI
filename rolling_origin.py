"""Rolling-origin evaluation: an ADDITIONAL experiment next to the fixed split in train_models.py.

Run:  python rolling_origin.py        (after preprocess.py; a few minutes, trains many small ANNs)

For every test year T in TEST_YEARS:
    train      1997 .. T-3
    validation T-2 .. T-1    (ANN early stopping and seed choice only)
    test       T             (predicted once; used for no choice at all)

Models, features, preprocessing and ANN settings are imported from train_models.py, not redefined here.
Nothing is saved to models/ and no existing report is touched: output goes to reports/rolling_origin/.
"""
import argparse
from pathlib import Path

import train_models as TM  # first: it sets the TensorFlow log level and the Matplotlib backend

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

import config as C

OUT_DIR = C.REPORT_DIR / "rolling_origin"
TEST_YEARS = list(range(2012, 2020))  # fixed in advance; 8 folds
VAL_YEARS = 2                         # same validation length as the fixed split
T = C.TARGET

BASELINE = "District-mean baseline"
LINEAR = {"Linear Regression": TM.NUM_ALL, "Linear Regression (no weather)": TM.NUM_NO_WEATHER}
ANN = {"ANN (all features)": TM.NUM_ALL, "ANN (no weather)": TM.NUM_NO_WEATHER}
METRICS = ["MAE", "RMSE", "R2"]


def split_fold(df: pd.DataFrame, test_year: int, val_years: int = VAL_YEARS):
    """Return (train, validation, test). Rows later than test_year are dropped before anything else happens."""
    past = df[df.year <= test_year].sort_values(["year", "district"]).reset_index(drop=True)
    val_start = test_year - val_years
    tr = past[past.year < val_start]
    va = past[(past.year >= val_start) & (past.year < test_year)]
    te = past[past.year == test_year]
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"Empty train, validation or test set for test year {test_year}")
    return tr, va, te


def run_fold(df: pd.DataFrame, test_year: int, seeds=TM.SEEDS):
    """Fit every model for one fold. Returns (rows, info): one row per model, seed and test district."""
    tr, va, te = split_fold(df, test_year)
    base = te[["district", "year", T]].rename(columns={T: "actual"})
    frames = []

    def add(model, pred, seed=None, val_loss=np.nan, best_epoch=np.nan):
        frames.append(base.assign(model=model, seed=seed, val_loss=val_loss, best_epoch=best_epoch,
                                  predicted=np.asarray(pred, dtype=float)))

    means = tr.groupby("district")[T].mean()
    add(BASELINE, te.district.map(means).fillna(tr[T].mean()))

    for name, num in LINEAR.items():
        lr = Pipeline([("pre", TM.make_preprocessor(num)), ("lr", LinearRegression())]).fit(tr[num + TM.CAT], tr[T])
        add(name, lr.predict(te[num + TM.CAT]))

    for name, num in ANN.items():
        pre = TM.make_preprocessor(num).fit(tr[num + TM.CAT])  # TRAIN ONLY
        for seed in seeds:
            r = TM.train_ann(pre, num, tr, va, te, seed)
            add(name, r["pred"]["test"], seed, r["val_loss"], r["best_epoch"])
        tf.keras.backend.clear_session()

    info = dict(test_year=test_year, train=f"{tr.year.min()}-{tr.year.max()}", val=f"{va.year.min()}-{va.year.max()}",
                n_train=len(tr), n_val=len(va), n_test=len(te),
                unseen_districts=", ".join(sorted(set(te.district) - set(tr.district))))
    return pd.concat(frames, ignore_index=True), info


def score(rows: pd.DataFrame):
    """Turn prediction rows into (seed_metrics, fold_metrics).

    ANNs get two entries per fold, so that one lucky seed cannot stand for the model:
      "seed average"    mean of each metric over the seeds (expected result of one training run)
      "val-selected"    the seed with the lowest validation loss (what train_models.py would save)
    """
    per_seed = []
    for (year, model, seed), g in rows.groupby(["year", "model", "seed"], dropna=False, sort=False):
        per_seed.append(dict(test_year=year, model=model, seed=seed, val_loss=g.val_loss.iloc[0],
                             best_epoch=g.best_epoch.iloc[0], **{k: v for k, v in TM.metrics(g.actual, g.predicted).items()
                                                                 if k in METRICS}))
    per_seed = pd.DataFrame(per_seed)

    folds = []
    for (year, model), g in per_seed.groupby(["test_year", "model"], sort=False):
        if model in ANN:
            folds.append(dict(test_year=year, model=f"{model}, seed average", **g[METRICS].mean().to_dict()))
            chosen = g.loc[g.val_loss.idxmin()]  # validation loss only, never a test metric
            folds.append(dict(test_year=year, model=f"{model}, val-selected", **chosen[METRICS].to_dict()))
        else:
            folds.append(dict(test_year=year, model=model, **g[METRICS].iloc[0].to_dict()))
    return per_seed, pd.DataFrame(folds)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation ACROSS FOLDS, plus a paired comparison with the district-mean baseline."""
    rmse = folds.pivot(index="test_year", columns="model", values="RMSE")
    out = []
    for model, g in folds.groupby("model", sort=False):
        row = dict(model=model, folds=len(g))
        for k in METRICS:
            row[f"{k}_mean"], row[f"{k}_std"] = g[k].mean(), g[k].std()
        diff = rmse[model] - rmse[BASELINE]
        row["RMSE_diff_vs_baseline"] = diff.mean()
        row["folds_beating_baseline"] = int((diff < 0).sum())
        out.append(row)
    return pd.DataFrame(out).sort_values("RMSE_mean").reset_index(drop=True)


def md_table(df: pd.DataFrame) -> str:
    cell = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    return ("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
            + "\n".join("| " + " | ".join(map(cell, r)) + " |" for r in df.itertuples(index=False)) + "\n")


def write_outputs(out_dir: Path, rows, info, per_seed, folds, summary, seeds):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.round(5).to_csv(out_dir / "predictions.csv", index=False)
    per_seed.round(5).to_csv(out_dir / "seed_metrics.csv", index=False)
    folds.round(5).to_csv(out_dir / "fold_metrics.csv", index=False)
    summary.round(5).to_csv(out_dir / "summary.csv", index=False)

    report = ["# Rolling-origin evaluation\n",
              "Generated by `rolling_origin.py`; every number is computed from the data.\n",
              f"Each test year T: train 1997..T-3, validate T-{VAL_YEARS}..T-1, test T. ANN seeds: {list(seeds)}. "
              f"Architecture: {TM.ARCH}. Errors are in t/ha.\n",
              "## Folds\n", md_table(pd.DataFrame(info)),
              "## Average across folds (sorted by RMSE)\n",
              "`std` is the spread between test years. `RMSE_diff_vs_baseline` below zero means better than the "
              "district-mean baseline.\n", md_table(summary)]
    for k in METRICS:
        wide = folds.pivot(index="test_year", columns="model", values=k)[summary.model].reset_index()
        report += [f"## {k} by test year\n", md_table(wide)]
    report += ["## Reading these results\n",
               "- Folds are not independent: training windows overlap and the same districts recur, so the standard "
               "deviation describes year-to-year variability and is not a confidence interval.",
               "- Cultivated area and June-September weather of the test year are inputs, so this measures estimation "
               "after the season, not forecasting.",
               "- No model learns from the two validation years; they only control ANN training.",
               "- The 2018-2019 results had already been seen before this experiment. Settings were not changed in "
               "response, but those two folds are not fresh evidence."]
    (out_dir / "report.md").write_text("\n".join(report) + "\n")


def main(out_dir=OUT_DIR, test_years=TEST_YEARS, seeds=TM.SEEDS):
    df = pd.read_csv(C.ANN_READY_CSV)
    all_rows, info = [], []
    for year in test_years:
        rows, i = run_fold(df, year, seeds)
        all_rows.append(rows)
        info.append(i)
        print(f"fold {year}: train {i['train']} ({i['n_train']}), val {i['val']} ({i['n_val']}), test ({i['n_test']}) done",
              flush=True)
    rows = pd.concat(all_rows, ignore_index=True)
    per_seed, folds = score(rows)
    summary = summarise(folds)
    write_outputs(Path(out_dir), rows, info, per_seed, folds, summary, seeds)
    print(summary.round(4).to_string(index=False))
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rolling-origin evaluation (does not change saved models).")
    parser.add_argument("--out", default=OUT_DIR, type=Path, help="output folder")
    main(parser.parse_args().out)
