"""Residual learning on top of the previous five-calendar-year district average.

Run:  python residual_experiment.py        (after preprocess.py; trains many small ANNs)

    baseline   = yield_avg5                      (known before year T, see lag_features.py)
    target     = actual yield - baseline
    prediction = baseline + predicted residual

    A  5-year average            no model
    Z  Zero correction           the residual pipeline with every residual set to 0 (must equal A)
    B  Original ANN              predicts yield; experiment D of lag_experiment.py
    C  Residual ANN              same inputs, layers and training as B, predicts the residual
    D  Residual Ridge            alpha chosen per fold by VALIDATION RMSE from ALPHAS

Folds, seeds, preprocessing and ANN training come from the existing modules. Output goes to reports/residual/ only.
"""
import argparse
from pathlib import Path

import lag_experiment as E  # first: imports train_models, which configures TensorFlow and Matplotlib

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

import config as C
import lag_features as L

R, TM = E.R, E.TM
T = C.TARGET
OUT_DIR = C.REPORT_DIR / "residual"
BASE = "yield_avg5"
NUM = TM.NUM_ALL + E.EXPERIMENTS["D"]
INPUTS = NUM + TM.CAT  # the target column is not in this list
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)  # fixed before the run

AVERAGE, ZERO = "A: 5-year average", "Z: Zero correction"
ORIGINAL, RESIDUAL, RIDGE = "B: Original ANN", "C: Residual ANN", "D: Residual Ridge"
METRICS = R.METRICS
WIN_FOLDS = 6  # same rule as before: lower mean RMSE AND wins in at least 6 of 8 folds


def to_residual(part: pd.DataFrame) -> pd.DataFrame:
    """Copy of part whose target is (actual - baseline). History features must already be built from real yields."""
    return part.assign(**{T: part[T] - part[BASE]})


def reconstruct(part: pd.DataFrame, residual) -> np.ndarray:
    return part[BASE].to_numpy(dtype=float) + np.asarray(residual, dtype=float)


def prepare_fold(df: pd.DataFrame, test_year: int):
    """(train, validation, test) with history features. Order: drop future rows -> features -> split."""
    past = L.add_history_features(df[df.year <= test_year])
    tr, va, te = R.split_fold(past, test_year)
    return tr[tr.year >= E.FIRST_YEAR], va, te


def select_alpha(train_res: pd.DataFrame, val_res: pd.DataFrame, alphas=ALPHAS):
    """Fit one Ridge per alpha on training residuals and keep the lowest validation RMSE. Test data never enters."""
    fitted, scores = {}, {}
    for alpha in alphas:
        model = Pipeline([("pre", TM.make_preprocessor(NUM)), ("ridge", Ridge(alpha=alpha))])
        fitted[alpha] = model.fit(train_res[INPUTS], train_res[T])
        scores[alpha] = TM.metrics(val_res[T], model.predict(val_res[INPUTS]))["RMSE"]
    best = min(scores, key=scores.get)
    return fitted[best], best, scores


def run_fold(df: pd.DataFrame, test_year: int, seeds=TM.SEEDS):
    """Test-year prediction rows for every model and seed."""
    tr, va, te = prepare_fold(df, test_year)
    tr_res, va_res, te_res = (to_residual(p) for p in (tr, va, te))
    frames = []

    def add(model, predicted, seed=None, val_loss=np.nan, best_epoch=np.nan, alpha=np.nan):
        frames.append(pd.DataFrame(dict(
            test_year=test_year, district=te.district.to_numpy(), actual=te[T].to_numpy(),
            baseline=te[BASE].to_numpy(), model=model, seed=seed, val_loss=val_loss, best_epoch=best_epoch,
            alpha=alpha, predicted=np.asarray(predicted, dtype=float))))

    add(AVERAGE, te[BASE])
    add(ZERO, reconstruct(te, np.zeros(len(te))))

    ridge, alpha, _ = select_alpha(tr_res, va_res)
    add(RIDGE, reconstruct(te, ridge.predict(te_res[INPUTS])), alpha=alpha)

    pre = TM.make_preprocessor(NUM).fit(tr[INPUTS])  # TRAIN ONLY; identical inputs for B and C
    for seed in seeds:
        r = TM.train_ann(pre, NUM, tr, va, te, seed)
        add(ORIGINAL, r["pred"]["test"], seed, r["val_loss"], r["best_epoch"])
        # squared error on the residual equals squared error on yield, so early stopping has the same meaning
        r = TM.train_ann(pre, NUM, tr_res, va_res, te_res, seed)
        add(RESIDUAL, reconstruct(te, r["pred"]["test"]), seed, r["val_loss"], r["best_epoch"])
    tf.keras.backend.clear_session()
    return pd.concat(frames, ignore_index=True)


def score(rows: pd.DataFrame):
    """(seed_metrics, fold_metrics). ANNs: the seed average is the headline; the seed with the lowest
    validation loss is listed separately."""
    per_seed = []
    for (year, model, seed), g in rows.groupby(["test_year", "model", "seed"], dropna=False, sort=False):
        m = TM.metrics(g.actual, g.predicted)
        per_seed.append(dict(test_year=year, model=model, seed=seed, val_loss=g.val_loss.iloc[0],
                             best_epoch=g.best_epoch.iloc[0], **{k: m[k] for k in METRICS}))
    per_seed = pd.DataFrame(per_seed)
    folds = []
    for (year, model), g in per_seed.groupby(["test_year", "model"], sort=False):
        folds.append(dict(test_year=year, model=model, **g[METRICS].mean().to_dict()))
        if g.val_loss.notna().any():
            chosen = g.loc[g.val_loss.idxmin()]
            folds.append(dict(test_year=year, model=f"{model} (val-selected seed)", **chosen[METRICS].to_dict()))
    return per_seed, pd.DataFrame(folds)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    out = folds.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index().sort_values("model").reset_index(drop=True)


def compare(folds: pd.DataFrame, against: str) -> pd.DataFrame:
    """Fold-by-fold RMSE of each model minus `against`. Negative = better."""
    rmse = folds.pivot(index="test_year", columns="model", values="RMSE")
    out = []
    for model in sorted(rmse.columns):
        if model in (against, AVERAGE, ZERO):
            continue
        diff = rmse[model] - rmse[against]
        won = int((diff < -1e-12).sum())
        out.append(dict(model=model, against=against, RMSE_diff=diff.mean(), best_fold=diff.min(),
                        worst_fold=diff.max(), folds_won=won, folds=len(diff),
                        meets_rule=bool(diff.mean() < 0 and won >= WIN_FOLDS * len(diff) / 8)))
    return pd.DataFrame(out)


def correction_diagnostics(rows: pd.DataFrame) -> pd.DataFrame:
    """Do predicted corrections point the right way? ANN predictions are averaged over seeds first."""
    mean = rows.groupby(["model", "test_year", "district"], sort=False)[["actual", "baseline", "predicted"]].mean()
    out = []
    for model, g in mean.groupby(level="model", sort=False):
        if model in (AVERAGE, ZERO):
            continue
        true, pred = g.actual - g.baseline, g.predicted - g.baseline
        big = pred.abs() > 1e-9
        out.append(dict(model=model, mean_abs_true_residual=true.abs().mean(), mean_abs_correction=pred.abs().mean(),
                        mean_correction=pred.mean(), correlation_with_true=float(np.corrcoef(true, pred)[0, 1]),
                        right_direction_share=float((np.sign(true[big]) == np.sign(pred[big])).mean())))
    return pd.DataFrame(out)


def write_outputs(out_dir: Path, rows, seed_metrics, folds, seeds):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarise(folds)
    vs_average, vs_original = compare(folds, AVERAGE), compare(folds, ORIGINAL)
    diagnostics = correction_diagnostics(rows)
    alphas = rows[rows.model == RIDGE].groupby("test_year", as_index=False).alpha.first()
    for name, table in [("predictions", rows), ("seed_metrics", seed_metrics), ("fold_metrics", folds),
                        ("summary", summary), ("vs_average", vs_average), ("vs_original_ann", vs_original),
                        ("correction_diagnostics", diagnostics), ("ridge_alpha", alphas)]:
        table.round(6).to_csv(out_dir / f"{name}.csv", index=False)

    report = ["# Residual learning on the five-year average\n",
              "Generated by `residual_experiment.py`; every number is computed from the data.\n",
              f"prediction = `{BASE}` + predicted residual. Same folds as `rolling_origin.py`, ANN seeds {list(seeds)}, "
              f"training rows from {E.FIRST_YEAR}. Ridge alphas {list(ALPHAS)}, chosen on validation RMSE. "
              "ANN rows are seed averages unless marked. Assumes earlier years' yields are published in time.\n",
              "## Average across test years\n", R.md_table(summary),
              "## Against the five-year average\n",
              f"`meets_rule`: lower mean RMSE and wins in at least {WIN_FOLDS} of 8 folds (set before the run).\n",
              R.md_table(vs_average), "## Against the original ANN\n", R.md_table(vs_original),
              "## Predicted corrections (test rows, all folds)\n", R.md_table(diagnostics),
              "## Ridge alpha chosen per fold\n", R.md_table(alphas)]
    for metric in METRICS:
        wide = folds.pivot(index="test_year", columns="model", values=metric)
        report += [f"## {metric} by test year\n", R.md_table(wide[sorted(wide.columns)].reset_index())]
    report += ["## Limitations\n",
               "- Exploratory: 2012-2019 had been examined several times before this experiment and no later year exists.",
               "- Folds share data and districts, so fold-to-fold spread is not a confidence interval.",
               "- Test-year area and June-September weather are inputs: estimation after the season, not forecasting."]
    (out_dir / "report.md").write_text("\n".join(report) + "\n")


def main(out_dir=OUT_DIR, test_years=R.TEST_YEARS, seeds=TM.SEEDS):
    df = pd.read_csv(C.ANN_READY_CSV)
    parts = []
    for year in test_years:
        parts.append(run_fold(df, year, seeds))
        print(f"fold {year} done", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    seed_metrics, folds = score(rows)
    write_outputs(Path(out_dir), rows, seed_metrics, folds, seeds)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Residual learning experiment (does not change saved models).")
    parser.add_argument("--out", default=OUT_DIR, type=Path, help="output folder")
    main(parser.parse_args().out)
