"""Train the four tuned models from notebook 03 (NESO_code_corrected) and save them for the app.

Run once, and again only if you change the models:  python train.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, r2_score,
                             root_mean_squared_error)

import forecaster as fc

ROOT = Path(__file__).parent
NOTEBOOK_END = pd.Timestamp("2026-11-06")  # the notebooks' data stopped here
HORIZONS = [(1, 1), (2, 7), (8, 14), (15, fc.MAX_DAYS_AHEAD)]


def scores(actual, pred):
    return {"RMSE": root_mean_squared_error(actual, pred), "MAE": mean_absolute_error(actual, pred),
            "R2": r2_score(actual, pred), "MAPE": 100 * mean_absolute_percentage_error(actual, pred)}


def error_summary(err):
    """Typical miss, and the range that held 80% of the errors (actual - predicted)."""
    return {"MAE": err.abs().mean(), "low": err.quantile(0.1), "high": err.quantile(0.9)}


def backtest(raw, model, features):
    """Replay forecasts made on past days, for each number of days ahead.

    These use the app's default wind and solar (recent average), as a real forecast would.
    """
    actual = raw[["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND"]]
    last_origin = raw.SETTLEMENT_DATE.max() - pd.Timedelta(days=fc.MAX_DAYS_AHEAD)
    runs = []
    for origin in pd.date_range(fc.TEST_START - pd.Timedelta(days=1), last_origin, freq="2D"):
        out = fc.forecast(raw[raw.SETTLEMENT_DATE <= origin], origin + pd.Timedelta(days=fc.MAX_DAYS_AHEAD),
                          model, features)
        runs.append(out.assign(days_ahead=(out.SETTLEMENT_DATE - origin).dt.days))
    runs = pd.concat(runs).merge(actual, on=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"])
    err = runs.ND - runs.PREDICTED_ND
    return [{"from": a, "to": b, **error_summary(err[runs.days_ahead.between(a, b)])} for a, b in HORIZONS]


def main():
    raw = fc.load_raw(ROOT / "data" / "demanddataupdate_2026.csv")
    table = fc.training_table(raw)
    train = table[table.SETTLEMENT_DATE < fc.TEST_START]
    test = table[table.SETTLEMENT_DATE.between(fc.TEST_START, NOTEBOOK_END)]
    new = table[table.SETTLEMENT_DATE > NOTEBOOK_END]
    unseen = table[table.SETTLEMENT_DATE >= fc.TEST_START]

    models = fc.make_models()
    results = {
        "train_start": str(train.SETTLEMENT_DATE.min().date()), "train_end": str(train.SETTLEMENT_DATE.max().date()),
        "test_start": str(test.SETTLEMENT_DATE.min().date()), "test_end": str(test.SETTLEMENT_DATE.max().date()),
        "new_start": str(new.SETTLEMENT_DATE.min().date()), "new_end": str(new.SETTLEMENT_DATE.max().date()),
        "models": {},
        "benchmark": {"test": scores(test.ND, test.ND_LAG_1D), "new": scores(new.ND, new.ND_LAG_1D)},
    }
    for name, model in models.items():
        cols = fc.MODEL_FEATURES[name]
        model.fit(train[cols], train.ND)
        results["models"][name] = {
            "test": scores(test.ND, model.predict(test[cols])),
            "new": scores(new.ND, model.predict(new[cols])),
            # error when the day's real wind and solar are known
            "recorded_weather": error_summary(unseen.ND - model.predict(unseen[cols])),
            "by_days_ahead": backtest(raw, model, cols),
        }
        r = results["models"][name]
        print(f"{name:<18} hold-out RMSE {r['test']['RMSE']:,.0f}  R2 {r['test']['R2']:.3f} | "
              f"new days RMSE {r['new']['RMSE']:,.0f} | MAE by days ahead "
              + ", ".join(f"{h['from']}-{h['to']}: {h['MAE']:,.0f}" for h in r["by_days_ahead"]))

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(models, ROOT / "models" / "models.joblib", compress=3)
    (ROOT / "models" / "results.json").write_text(json.dumps(results, indent=2))
    print("Saved to models/")


if __name__ == "__main__":
    main()
