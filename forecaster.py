"""Features, models and day-ahead forecasting for GB National Demand (ND).

The features and model settings are copied from the notebooks in NESO_code_corrected:
  01_preprocessing_eda  -> build_features()
  03_model_evaluation   -> PI_FEATURES, make_models() (the tuned settings)
The feature order matters: the tree models give slightly different results if it changes.
"""
import holidays
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

RANDOM_STATE = 42
TARGET = "ND"
TEST_START = pd.Timestamp("2026-09-07")  # same hold-out split as the notebooks
MAX_DAYS_AHEAD = 28

RAW_COLUMNS = [
    "SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND",
    "EMBEDDED_WIND_GENERATION", "EMBEDDED_WIND_CAPACITY",
    "EMBEDDED_SOLAR_GENERATION", "EMBEDDED_SOLAR_CAPACITY",
]

ALL_FEATURES = [
    "SETTLEMENT_PERIOD", "hour", "month", "day", "day_of_week", "is_weekend",
    "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION", "TOTAL_RENEWABLE_GENERATION",
    "WIND_UTILISATION", "SOLAR_UTILISATION",
    "SP_SIN", "SP_COS", "DOY_SIN", "DOY_COS", "DOW_SIN", "DOW_COS", "IS_BANK_HOLIDAY",
    "ND_LAG_1D", "ND_LAG_7D", "ND_PREV_DAY_MEAN", "ND_PREV_DAY_MAX",
]
# The permutation-importance subset chosen in notebook 03, in the same order.
PI_FEATURES = [
    "TOTAL_RENEWABLE_GENERATION", "ND_LAG_1D", "SP_SIN", "day_of_week", "ND_LAG_7D", "SP_COS", "ND_PREV_DAY_MAX",
    "SETTLEMENT_PERIOD", "EMBEDDED_SOLAR_GENERATION", "EMBEDDED_WIND_GENERATION", "DOW_SIN", "SOLAR_UTILISATION",
    "IS_BANK_HOLIDAY",
]
MODEL_FEATURES = {
    "SVR": PI_FEATURES,
    "Gradient Boosting": PI_FEATURES,
    "MLR": ALL_FEATURES,
    "Random Forest": PI_FEATURES,
}


def make_models():
    """The four models with the settings GridSearchCV picked in notebook 03."""
    return {
        "SVR": TransformedTargetRegressor(
            regressor=Pipeline([("scaler", StandardScaler()), ("model", SVR(C=3, epsilon=0.05, gamma=0.01))]),
            transformer=StandardScaler()),
        "Gradient Boosting": HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=800, max_leaf_nodes=31, l2_regularization=1.0, random_state=RANDOM_STATE),
        "MLR": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()), ("model", Ridge(alpha=1000))]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=20, max_features=0.5, min_samples_leaf=1,
            n_jobs=-1, random_state=RANDOM_STATE),
    }


# ---------------------------------------------------------------- data

def load_raw(source):
    """Read a NESO historic demand CSV. Raises ValueError if it cannot be used."""
    df = pd.read_csv(source)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("The file is missing these columns: " + ", ".join(missing))
    # NESO marks rows it has only forecast so far with F; those are not real demand.
    if "FORECAST_ACTUAL_INDICATOR" in df.columns:
        df = df[df.FORECAST_ACTUAL_INDICATOR == "A"]
    df = df[RAW_COLUMNS].copy()
    df["SETTLEMENT_DATE"] = _parse_dates(df.SETTLEMENT_DATE)
    for col in RAW_COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    if df.empty:
        raise ValueError("The file has no rows of actual demand.")
    df["SETTLEMENT_PERIOD"] = df.SETTLEMENT_PERIOD.astype(int)
    return _tidy(df)


def _parse_dates(s):
    s = s.astype(str).str.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y"):  # the two formats NESO publishes
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        if parsed.notna().all():
            return parsed
    raise ValueError("Dates must look like 2026-11-22 or 22-NOV-2026. "
                     "If Excel changed them, download the file from NESO again.")


def _tidy(df):
    return (df.drop_duplicates(["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"], keep="last")
              .sort_values(["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"]).reset_index(drop=True))


def combine(old, new):
    """Add newer rows to the history; where both have a row, the new one wins."""
    return _tidy(pd.concat([old, new], ignore_index=True))


def periods_in_day(date):
    """48 half-hours, except 46 and 50 on the UK clock-change days."""
    last_sunday = date.day_of_week == 6 and date.day > 24
    if last_sunday and date.month == 3:
        return 46
    if last_sunday and date.month == 10:
        return 50
    return 48


def complete_days(df):
    """Drop days with half-hours missing, such as a last day that was still in progress."""
    size = df.groupby("SETTLEMENT_DATE").size()
    full = [d for d, n in size.items() if n == periods_in_day(d)]
    return df[df.SETTLEMENT_DATE.isin(full)].reset_index(drop=True)


# ---------------------------------------------------------------- features

def bank_holidays(years):
    return holidays.UK(subdiv="ENG", years=list(years))


def add_renewable_features(f):
    """Total and percentage-of-capacity features. `f` is a table, or a single row of one."""
    f["TOTAL_RENEWABLE_GENERATION"] = f.EMBEDDED_WIND_GENERATION + f.EMBEDDED_SOLAR_GENERATION
    f["WIND_UTILISATION"] = f.EMBEDDED_WIND_GENERATION / f.EMBEDDED_WIND_CAPACITY * 100
    f["SOLAR_UTILISATION"] = f.EMBEDDED_SOLAR_GENERATION / f.EMBEDDED_SOLAR_CAPACITY * 100
    return f


def build_features(df, fill_lags=False):
    """The feature engineering of notebook 01. Rows whose lags are unknown get NaN.

    fill_lags=True is for forecasting: periods 47-50 next to a clock change have no
    matching period on the lag day, so they use that day's last period instead.
    """
    f = df.copy()
    d, sp = f.SETTLEMENT_DATE, f.SETTLEMENT_PERIOD

    f["hour"] = np.minimum((sp - 1) // 2, 23)
    f["month"], f["day"], f["day_of_week"] = d.dt.month, d.dt.day, d.dt.day_of_week
    f["is_weekend"] = (f.day_of_week >= 5).astype(int)
    hols = bank_holidays(d.dt.year.unique().tolist())
    f["IS_BANK_HOLIDAY"] = d.dt.date.map(lambda x: x in hols).astype(int)

    f["SP_SIN"], f["SP_COS"] = np.sin(2 * np.pi * sp / 48), np.cos(2 * np.pi * sp / 48)
    doy = d.dt.day_of_year
    f["DOY_SIN"], f["DOY_COS"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["DOW_SIN"], f["DOW_COS"] = np.sin(2 * np.pi * f.day_of_week / 7), np.cos(2 * np.pi * f.day_of_week / 7)

    f = add_renewable_features(f)

    nd = df.set_index(["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"]).ND
    last_period = df.groupby("SETTLEMENT_DATE").SETTLEMENT_PERIOD.max()
    for k, name in [(1, "ND_LAG_1D"), (7, "ND_LAG_7D")]:
        lag_day, lag_sp = d - pd.Timedelta(days=k), sp
        if fill_lags:
            lag_sp = np.minimum(sp, lag_day.map(last_period).fillna(sp)).astype(int)
        f[name] = nd.reindex(pd.MultiIndex.from_arrays([lag_day, lag_sp])).to_numpy()

    by_day = df.groupby("SETTLEMENT_DATE").ND
    prev_day = d - pd.Timedelta(days=1)
    f["ND_PREV_DAY_MEAN"] = prev_day.map(by_day.mean())
    f["ND_PREV_DAY_MAX"] = prev_day.map(by_day.max())
    return f


def training_table(raw):
    return build_features(raw).dropna(subset=ALL_FEATURES + [TARGET]).reset_index(drop=True)


# ---------------------------------------------------------------- forecasting

def typical_renewables(history, date, days=14):
    """Average wind and solar shape over the last `days` of data, as a stand-in forecast."""
    recent = history[history.SETTLEMENT_DATE > history.SETTLEMENT_DATE.max() - pd.Timedelta(days=days)]
    shape = recent.groupby("SETTLEMENT_PERIOD")[["EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION"]].mean()
    shape = shape.reindex(range(1, periods_in_day(date) + 1)).ffill()
    last = history.iloc[-1]
    return shape.assign(EMBEDDED_WIND_CAPACITY=last.EMBEDDED_WIND_CAPACITY,
                        EMBEDDED_SOLAR_CAPACITY=last.EMBEDDED_SOLAR_CAPACITY).reset_index()


def missing_lag_days(history, date):
    """Days a forecast for `date` needs (yesterday and a week ago) that have gaps in the data."""
    last = history.SETTLEMENT_DATE.max()
    first_step = min(date, last + pd.Timedelta(days=1))
    steps = pd.date_range(first_step, date)
    needed = {s - pd.Timedelta(days=k) for s in steps for k in (1, 7)}
    counts = history.groupby("SETTLEMENT_DATE").size()
    return sorted(d for d in needed if d <= last and counts.get(d, 0) < periods_in_day(d))


def forecast(history, date, model, features, renewables=None):
    """Forecast `date` half-hour by half-hour using only demand from before that date.

    If `date` is more than one day after the data ends, the days in between are
    forecast first and their predictions are used as the missing lagged demand.
    `renewables` is the wind and solar for `date`; the default is the recent average.
    Returns every forecast day, the last one being `date`.
    """
    known = history[history.SETTLEMENT_DATE < date]
    start = min(date, known.SETTLEMENT_DATE.max() + pd.Timedelta(days=1))
    window = known[known.SETTLEMENT_DATE >= start - pd.Timedelta(days=8)]

    days = []
    for day in pd.date_range(start, date):
        ren = renewables if renewables is not None and day == date else typical_renewables(known, day)
        window = pd.concat([window, ren.assign(SETTLEMENT_DATE=day, ND=np.nan)], ignore_index=True)
        is_day = window.SETTLEMENT_DATE == day
        table = build_features(window, fill_lags=True)[is_day].drop(columns="ND")
        table["PREDICTED_ND"] = model.predict(table[features])
        window.loc[is_day, "ND"] = table.PREDICTED_ND
        days.append(table)
    return pd.concat(days, ignore_index=True)


def period_label(sp):
    """Settlement period 1 -> '00:00'. Periods 49 and 50 exist only when the clocks go back."""
    minutes = (int(sp) - 1) * 30
    return f"{minutes // 60:02d}:{minutes % 60:02d}"
