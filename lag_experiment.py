"""Do past district yields help? Experiments A-D on the same rolling-origin folds.

Run:  python lag_experiment.py        (after preprocess.py; trains many small ANNs)

    A  existing features
    B  A + previous year's yield (+ lag1_missing flag)
    C  B + 3-year average (+ history_count_3)
    D  C + 5-year average (+ history_count_5)

Plus two references with no model: last year's yield and the five-calendar-year district average.
Folds, seeds, preprocessing, ANN layers and training settings come from rolling_origin.py / train_models.py.
All experiments drop the first data year (no history exists for it), so they train on identical rows.
Output goes to reports/lag_features/ only; no model is saved.
"""
import argparse
from pathlib import Path

import rolling_origin as R  # first: imports train_models, which configures TensorFlow and Matplotlib

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

import config as C
import lag_features as L

TM = R.TM
T = C.TARGET
OUT_DIR = C.REPORT_DIR / "lag_features"
FIRST_YEAR = 1998  # 1997 has no earlier data, so it has no history features
EXPERIMENTS = {
    "A": [],
    "B": ["yield_lag1", "lag1_missing"],
    "C": ["yield_lag1", "lag1_missing", "yield_avg3", "history_count_3"],
    "D": ["yield_lag1", "lag1_missing", "yield_avg3", "history_count_3", "yield_avg5", "history_count_5"],
}
REFERENCES = {"Previous year's yield": "yield_lag1", "Previous 5-year average": "yield_avg5"}
AVG = ", seed average"
WIN_FOLDS = 6  # decided before the run: "better" needs a lower mean RMSE AND wins in at least this many of 8 folds


def run_fold(df, test_year, seeds=TM.SEEDS, experiments=tuple(EXPERIMENTS), first_year=FIRST_YEAR):
    """Prediction rows (validation and test) for every experiment, model and seed in one fold."""
    past = L.add_history_features(df[df.year <= test_year])  # future rows are removed BEFORE features are built
    tr, va, te = R.split_fold(past, test_year)
    tr = tr[tr.year >= first_year]
    frames = []

    def add(exp, model, split, part, pred, seed=None, val_loss=np.nan, best_epoch=np.nan):
        frames.append(part[["district", "year", T, "history_count_3", "history_count_5", "lag1_missing"]]
                      .rename(columns={T: "actual"})
                      .assign(experiment=exp, model=model, split=split, seed=seed, val_loss=val_loss,
                              best_epoch=best_epoch, predicted=np.asarray(pred, dtype=float)))

    means = tr.groupby("district")[T].mean()
    for split, part in (("val", va), ("test", te)):
        add("reference", R.BASELINE, split, part, part.district.map(means).fillna(tr[T].mean()))
        for name, column in REFERENCES.items():
            add("reference", name, split, part, part[column])

    for exp in experiments:
        extra = EXPERIMENTS[exp]
        for name, num in R.LINEAR.items():
            cols = num + extra + TM.CAT
            lr = Pipeline([("pre", TM.make_preprocessor(num + extra)), ("lr", LinearRegression())]).fit(tr[cols], tr[T])
            add(exp, name, "val", va, lr.predict(va[cols]))
            add(exp, name, "test", te, lr.predict(te[cols]))
        for name, num in R.ANN.items():
            pre = TM.make_preprocessor(num + extra).fit(tr[num + extra + TM.CAT])  # TRAIN ONLY
            for seed in seeds:
                r = TM.train_ann(pre, num + extra, tr, va, te, seed)
                for split, part in (("val", va), ("test", te)):
                    add(exp, name, split, part, r["pred"][split], seed, r["val_loss"], r["best_epoch"])
            tf.keras.backend.clear_session()

    return pd.concat(frames, ignore_index=True).assign(test_year=test_year, n_train=len(tr))


def score(rows):
    """(seed_metrics, fold_metrics) per experiment and split, using the rolling-origin scoring rules."""
    seeds, folds = [], []
    for (exp, split), g in rows.groupby(["experiment", "split"], sort=False):
        # R.score groups by its 'year' column; in validation rows that must be the fold, not the row's own year
        s, f = R.score(g.assign(year=g.test_year))
        seeds.append(s.assign(experiment=exp, split=split))
        folds.append(f.assign(experiment=exp, split=split))
    return pd.concat(seeds, ignore_index=True), pd.concat(folds, ignore_index=True)


def summarise(folds):
    """Mean and std across folds of the TEST metrics, one row per experiment and model."""
    test = folds[folds.split == "test"]
    out = test.groupby(["experiment", "model"], sort=False)[R.METRICS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def paired(folds, other_experiment, other_model):
    """RMSE of every experiment/model minus a comparator, fold by fold. Negative difference = better."""
    rmse = folds[folds.split == "test"].pivot(index="test_year", columns=["experiment", "model"], values="RMSE")
    out = []
    for exp, model in rmse.columns:
        if exp == "reference":
            continue
        other = (other_experiment, other_model or model)
        diff = rmse[(exp, model)] - rmse[other]
        out.append(dict(experiment=exp, model=model, against=f"{other[0]}: {other[1]}", RMSE_diff=diff.mean(),
                        best_fold=diff.min(), worst_fold=diff.max(), folds_won=int((diff < 0).sum())))
    return pd.DataFrame(out)


def validation_selected(folds):
    """In each fold choose the feature set with the lowest VALIDATION RMSE, then report its test metrics."""
    models = folds[folds.experiment != "reference"]
    val = models[models.split == "val"]
    chosen = val.loc[val.groupby(["test_year", "model"], sort=False).RMSE.idxmin(), ["test_year", "model", "experiment"]]
    return chosen.merge(models[models.split == "test"], on=["test_year", "model", "experiment"])


def coverage_table(rows):
    """How many test rows had complete, partial or no history, per window."""
    one = rows[(rows.split == "test") & (rows.model == R.BASELINE)]
    table = {f"{w}-year average": L.coverage(one[f"history_count_{w}"], w).value_counts() for w in L.WINDOWS}
    return (pd.DataFrame(table).reindex(["complete", "partial", "none (fallback)"]).fillna(0).astype(int)
            .rename_axis("history").reset_index())


def error_by_coverage(rows):
    """Test MAE split by how complete the 5-year history was (rows pooled over folds; ANN = mean over seeds)."""
    test = rows[(rows.split == "test") & rows.experiment.isin(["reference", "D"])].copy()
    test["history"] = L.coverage(test.history_count_5, 5)
    test["abs_error"] = (test.predicted - test.actual).abs()
    out = test.pivot_table(index="model", columns="history", values="abs_error", aggfunc="mean", sort=False)
    return out.reset_index()


def write_outputs(out_dir, rows, seed_metrics, folds, seeds):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarise(folds)
    vs_a = pd.concat([paired(folds, "A", None)]).query("experiment != 'A'").copy()
    n_folds = folds.test_year.nunique()
    vs_a["meets_rule"] = (vs_a.RMSE_diff < 0) & (vs_a.folds_won >= WIN_FOLDS * n_folds / 8)
    vs_ref = pd.concat([paired(folds, "reference", name) for name in [R.BASELINE, *REFERENCES]], ignore_index=True)
    selected = validation_selected(folds)

    for name, table in [("predictions", rows), ("seed_metrics", seed_metrics), ("fold_metrics", folds),
                        ("summary", summary), ("vs_experiment_A", vs_a), ("vs_references", vs_ref),
                        ("validation_selected", selected)]:
        table.round(5).to_csv(out_dir / f"{name}.csv", index=False)

    keep = summary.model.str.endswith(AVG) | ~summary.model.str.contains("val-selected")
    main_rows = summary[keep]
    sel_summary = (selected[~selected.model.str.contains("val-selected")].groupby("model", sort=False)
                   .agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), MAE_mean=("MAE", "mean"),
                        R2_mean=("R2", "mean"), sets_chosen=("experiment", lambda s: " ".join(s))).reset_index())
    report = [
        "# Historical yield features (experiments A-D)\n",
        "Generated by `lag_experiment.py`; every number is computed from the data.\n",
        "**Assumption:** earlier years' final yields are published before the current year is estimated (sequential "
        "one-year-ahead estimation). The dataset has no publication dates, so this is not verified.\n",
        f"Same folds as `rolling_origin.py`. ANN seeds {list(seeds)}. Rows from before {FIRST_YEAR} are not used for "
        "training, in every experiment. A = existing features; B = +last year; C = B +3-year average; "
        "D = C +5-year average. Missing history: district's earlier mean, else all districts' earlier mean.\n",
        "## History available for test rows\n", R.md_table(coverage_table(rows)),
        "## Average across test years (ANN = seed average)\n", R.md_table(main_rows),
        "## Against experiment A (same model)\n",
        f"`meets_rule`: lower mean RMSE and wins in at least {WIN_FOLDS} of 8 folds (set before the run).\n",
        R.md_table(vs_a[~vs_a.model.str.contains("val-selected")]),
        "## Against the reference baselines\n", R.md_table(vs_ref[~vs_ref.model.str.contains("val-selected")]),
        "## Feature set chosen on validation RMSE, fold by fold\n", R.md_table(sel_summary),
        "## Test MAE by completeness of the 5-year history (experiment D and references)\n",
        R.md_table(error_by_coverage(rows).query("~model.str.contains('val-selected')")),
    ]
    test = folds[(folds.split == "test") & ~folds.model.str.contains("val-selected")]
    for metric in R.METRICS:
        wide = test.assign(column=test.experiment + ": " + test.model.str.replace(AVG, "", regex=False))
        report += [f"## {metric} by test year\n",
                   R.md_table(wide.pivot(index="test_year", columns="column", values=metric).T
                              .rename(columns=str).rename_axis("experiment: model").reset_index())]
    report += ["## Limitations\n",
               "- Exploratory: the 2012-2019 results had been seen before this experiment, and many comparisons are made.",
               "- Folds share data and districts, so fold-to-fold spread is not a confidence interval.",
               "- B-D see yields of T-2 and T-1; A and the district-mean baseline use nothing after T-3. The two "
               "references see the same recent years as B-D.",
               "- Area and June-September weather of the test year are still inputs: estimation after the season."]
    (out_dir / "report.md").write_text("\n".join(report) + "\n")
    return summary, vs_a, vs_ref


def main(out_dir=OUT_DIR, test_years=R.TEST_YEARS, seeds=TM.SEEDS):
    df = pd.read_csv(C.ANN_READY_CSV)
    parts = []
    for year in test_years:
        parts.append(run_fold(df, year, seeds))
        print(f"fold {year} done (train rows {parts[-1].n_train.iloc[0]})", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    seed_metrics, folds = score(rows)
    write_outputs(Path(out_dir), rows, seed_metrics, folds, seeds)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Historical yield feature experiments (does not change saved models).")
    parser.add_argument("--out", default=OUT_DIR, type=Path, help="output folder")
    main(parser.parse_args().out)
