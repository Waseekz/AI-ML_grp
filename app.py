"""Streamlit app: forecast GB National Demand with the models from the notebooks.

Start it with:  .venv\\Scripts\\python.exe -m streamlit run app.py
"""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

import forecaster as fc

ROOT = Path(__file__).parent
MODELS_FILE = ROOT / "models" / "models.joblib"
NESO_URL = "https://www.neso.energy/data-portal/historic-demand-data/historic_demand_data_2026"
MODEL_LABELS = {
    "SVR": "SVR (final model)",
    "Gradient Boosting": "Gradient Boosting",
    "MLR": "MLR with interactions",
    "Random Forest": "Random Forest",
}
WIND, SOLAR = "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION"

st.set_page_config(page_title="GB demand forecast", page_icon=":material/bolt:", layout="wide")


# ---------------------------------------------------------------- loading

# `version` is the time the models were saved, so an open app picks up new models after train.py runs.

@st.cache_resource(show_spinner="Loading the models…", max_entries=1)
def load_models(version):
    return joblib.load(MODELS_FILE)


@st.cache_data
def load_results(version):
    return json.loads((ROOT / "models" / "results.json").read_text())


@st.cache_data
def load_history(upload):
    history = fc.load_raw(ROOT / "data" / "demanddataupdate_2026.csv")
    if upload is not None:
        history = fc.combine(history, fc.load_raw(upload))
    return fc.complete_days(history)


@st.cache_data(show_spinner="Forecasting…")
def run_forecast(history, date, model_name, version, renewables=None):
    """The forecast table for `date` only."""
    out = fc.forecast(history, date, load_models(version)[model_name], fc.MODEL_FEATURES[model_name], renewables)
    return out[out.SETTLEMENT_DATE == date].reset_index(drop=True)


def mw(x):
    return f"{x:,.0f} MW"


def long_date(d):
    return f"{d:%A} {d.day} {d:%B %Y}"


def short_date(d):
    d = pd.Timestamp(d)
    return f"{d.day} {d:%b %Y}"


def expected_error(model_name, days_ahead):
    """Measured errors for a forecast this many days past the data (0 = wind and solar are known)."""
    r = results["models"][model_name]
    if days_ahead == 0:
        return r["recorded_weather"]
    return next(h for h in r["by_days_ahead"] if h["from"] <= days_ahead <= h["to"])


# ---------------------------------------------------------------- sidebar

if not MODELS_FILE.exists():
    st.error("The models have not been trained yet. Run `python train.py` in this folder, then reload the page.")
    st.stop()
model_version = MODELS_FILE.stat().st_mtime
results = load_results(model_version)

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
    upload = st.file_uploader("Add newer demand data (CSV)", type="csv",
                              help="Use NESO's Historic Demand Data file. Newer data makes forecasts more accurate.")
    try:
        history = load_history(upload)
    except (ValueError, UnicodeDecodeError) as e:
        st.error(f"That file could not be used, so the app is still on its original data. {e}")
        history = load_history(None)
    data_start, data_end = history.SETTLEMENT_DATE.min(), history.SETTLEMENT_DATE.max()
    st.caption(f"Demand data runs to **{short_date(data_end)}**. [Get the latest file from NESO]({NESO_URL}).")
    st.caption("Supported by National Energy SO Open Data")

first_day = (data_start + pd.Timedelta(days=8)).date()
next_day = (data_end + pd.Timedelta(days=1)).date()
last_day = (data_end + pd.Timedelta(days=fc.MAX_DAYS_AHEAD)).date()


def check_gaps(date):
    gaps = fc.missing_lag_days(history, date)
    if gaps:
        st.error("This day cannot be forecast because the demand data is incomplete for "
                 + ", ".join(short_date(g) for g in gaps) + ". Pick another day or add a fuller data file.")
    return bool(gaps)


# ---------------------------------------------------------------- tab 1: a whole day

def scaled(values, default, chosen, capacity):
    """Keep the shape of the day but move its level to the one chosen on the slider."""
    if chosen == default:
        return values
    if default == 0:
        return values * 0 + chosen
    return (values * chosen / default).clip(upper=capacity)


def day_chart(table, actual, error):
    dark = st.context.theme.type == "dark"
    colours = {"Forecast": "#338ced" if dark else "#257de0", "Actual": "#e76624" if dark else "#f47230"}

    wide = pd.DataFrame({
        "Hour": (table.SETTLEMENT_PERIOD - 1) / 2,
        "Time": table.SETTLEMENT_PERIOD.map(fc.period_label),
        "Forecast": table.PREDICTED_ND,
        "Low": table.PREDICTED_ND + error["low"],
        "High": table.PREDICTED_ND + error["high"],
    })
    series = ["Forecast"]
    if not actual.empty:
        wide["Actual"] = table.SETTLEMENT_PERIOD.map(actual.set_index("SETTLEMENT_PERIOD").ND)
        series.append("Actual")

    x = alt.X("Hour:Q", title="Time of day", scale=alt.Scale(domain=[0, wide.Hour.max()], nice=False),
              axis=alt.Axis(values=list(range(0, 25, 3)), labelExpr="format(datum.value, '02') + ':00'", grid=False))
    y_title = "National Demand (MW)"
    band = alt.Chart(wide).mark_area(opacity=0.14, color=colours["Forecast"]).encode(
        x=x, y=alt.Y("Low:Q", title=y_title, scale=alt.Scale(zero=False)), y2="High:Q")
    lines = alt.Chart(wide).transform_fold(series, as_=["Series", "MW"]).mark_line(
        strokeWidth=2, strokeJoin="round", strokeCap="round").encode(
        x=x, y=alt.Y("MW:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", title=None, sort=series,
                        scale=alt.Scale(domain=series, range=[colours[s] for s in series]),
                        legend=alt.Legend(orient="top") if len(series) > 1 else None))
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["Hour"], empty=False)
    rule = alt.Chart(wide).mark_rule(strokeWidth=1, color="#888888").encode(
        x=x, opacity=alt.condition(hover, alt.value(0.7), alt.value(0)),
        tooltip=["Time:N"] + [alt.Tooltip(f"{s}:Q", title=f"{s} (MW)", format=",.0f") for s in series]
        + [alt.Tooltip("Low:Q", title="Range from (MW)", format=",.0f"),
           alt.Tooltip("High:Q", title="Range to (MW)", format=",.0f")]).add_params(hover)
    return (band + lines + rule).properties(height=400)


def forecast_tab():
    inputs = st.columns(3, gap="large")
    date = pd.Timestamp(inputs[0].date_input(
        "Day to forecast", value=next_day, min_value=first_day, max_value=last_day, format="DD/MM/YYYY"))
    if check_gaps(date):
        return

    actual = history[history.SETTLEMENT_DATE == date]
    known = history[history.SETTLEMENT_DATE < date]
    days_ahead = (date - known.SETTLEMENT_DATE.max()).days if actual.empty else 0
    if actual.empty:
        renewables, source = fc.typical_renewables(known, date), f"average of the 14 days to {short_date(data_end)}"
    else:
        renewables, source = actual.drop(columns=["SETTLEMENT_DATE", "ND"]).reset_index(drop=True), "recorded that day"

    wind_cap, solar_cap = int(renewables.EMBEDDED_WIND_CAPACITY.max()), int(renewables.EMBEDDED_SOLAR_CAPACITY.max())
    wind_default, solar_default = int(round(renewables[WIND].mean(), -1)), int(round(renewables[SOLAR].max(), -1))
    wind = inputs[1].slider("Average wind output (MW)", 0, wind_cap, wind_default, step=10,
                            help=f"Small wind farms on local networks. Starts at the {source}.")
    solar = inputs[2].slider("Midday solar peak (MW)", 0, solar_cap, solar_default, step=10,
                             help=f"Rooftop and other local solar. Starts at the {source}.")
    renewables = renewables.assign(**{WIND: scaled(renewables[WIND], wind_default, wind, wind_cap),
                                      SOLAR: scaled(renewables[SOLAR], solar_default, solar, solar_cap)})

    table = run_forecast(history, date, model_name, model_version, renewables)
    error = expected_error(model_name, days_ahead)
    pred = table.PREDICTED_ND
    peak, low = table.loc[pred.idxmax()], table.loc[pred.idxmin()]

    st.subheader(long_date(date))
    if days_ahead > 14:
        st.warning(f"This day is {days_ahead} days after the demand data ends, so treat it as a rough guide. Forecasts "
                   f"this far ahead missed by {mw(error['MAE'])} on average, and were usually too low. "
                   "Add newer data in the sidebar for a better one.", icon=":material/warning:")
    elif days_ahead > 1:
        st.info(f"This day is {days_ahead} days after the demand data ends, so the app forecasts each day "
                "in between first and builds on those.", icon=":material/info:")
    elif date <= pd.Timestamp(results["train_end"]):
        st.info("The models were trained on this day, so the match with actual demand looks better than a "
                f"real forecast would. Pick a day after {short_date(results['train_end'])} for a fair test.",
                icon=":material/info:")

    tiles = st.columns(4)
    tiles[0].metric("Peak demand", mw(peak.PREDICTED_ND), f"at {fc.period_label(peak.SETTLEMENT_PERIOD)}",
                    delta_color="off", delta_arrow="off")
    tiles[1].metric("Lowest demand", mw(low.PREDICTED_ND), f"at {fc.period_label(low.SETTLEMENT_PERIOD)}",
                    delta_color="off", delta_arrow="off")
    tiles[2].metric("Average demand", mw(pred.mean()))
    if actual.empty:
        tiles[3].metric("Typical miss", mw(error["MAE"]),
                        help="Average error of past forecasts made this many days ahead.")
    else:
        miss = (actual.set_index("SETTLEMENT_PERIOD").ND - table.set_index("SETTLEMENT_PERIOD").PREDICTED_ND).abs()
        tiles[3].metric("Average miss on this day", mw(miss.mean()))

    st.altair_chart(day_chart(table, actual, error), width="stretch")
    st.caption("The shaded range held 8 in 10 actual values when the model was tested on unseen days.")
    if fc.periods_in_day(date) != 48:
        st.caption(f"The clocks change on this day, so it has {fc.periods_in_day(date)} half-hours. "
                   "Times are counted from midnight.")

    export = pd.DataFrame({
        "Date": date.date(), "Settlement period": table.SETTLEMENT_PERIOD,
        "Time": table.SETTLEMENT_PERIOD.map(fc.period_label), "Forecast (MW)": pred.round().astype(int),
        "Range from (MW)": (pred + error["low"]).round().astype(int),
        "Range to (MW)": (pred + error["high"]).round().astype(int),
        "Wind (MW)": table[WIND].round().astype(int), "Solar (MW)": table[SOLAR].round().astype(int),
    })
    if not actual.empty:
        export["Actual (MW)"] = table.SETTLEMENT_PERIOD.map(actual.set_index("SETTLEMENT_PERIOD").ND)
    with st.expander("See every half-hour"):
        st.dataframe(export, hide_index=True, width="stretch")
    st.download_button("Download forecast (CSV)", export.to_csv(index=False),
                       f"demand_forecast_{date:%Y-%m-%d}.csv", "text/csv", icon=":material/download:")


# ---------------------------------------------------------------- tab 2: one half-hour

def single_tab():
    st.write("Set the conditions yourself and see what each model predicts. "
             "The boxes start with the app's own values for the day and time you pick.")
    top = st.columns(2, gap="large")
    date = pd.Timestamp(top[0].date_input(
        "Day", value=next_day, min_value=first_day, max_value=last_day, format="DD/MM/YYYY", key="single_day"))
    if check_gaps(date):
        return
    period = top[1].selectbox("Time", range(1, fc.periods_in_day(date) + 1), index=35, format_func=fc.period_label)

    actual = history[history.SETTLEMENT_DATE == date]
    renewables = None if actual.empty else actual.drop(columns=["SETTLEMENT_DATE", "ND"]).reset_index(drop=True)
    day = run_forecast(history, date, model_name, model_version, renewables)
    row = day[day.SETTLEMENT_PERIOD == period].iloc[0].copy()

    def box(col, label, field, lo, hi):
        row[field] = col.number_input(label, lo, hi, int(min(max(round(row[field]), lo), hi)), step=100)

    # Demand boxes stop at the range the models were trained on: outside it they only guess.
    left, right = st.columns(2, gap="large")
    box(left, "Demand at this time yesterday (MW)", "ND_LAG_1D", 12000, 48000)
    box(right, "Demand at this time a week ago (MW)", "ND_LAG_7D", 12000, 48000)
    box(left, "Wind output (MW)", WIND, 0, int(row.EMBEDDED_WIND_CAPACITY))
    box(right, "Solar output (MW)", SOLAR, 0, int(row.EMBEDDED_SOLAR_CAPACITY))
    box(left, "Yesterday's peak demand (MW)", "ND_PREV_DAY_MAX", 12000, 48000)
    box(right, "Yesterday's average demand (MW)", "ND_PREV_DAY_MEAN", 12000, 48000)
    row = fc.add_renewable_features(row)

    x = pd.DataFrame([row])[fc.ALL_FEATURES].astype(float)
    preds = {name: m.predict(x[fc.MODEL_FEATURES[name]])[0] for name, m in load_models(model_version).items()}
    error = expected_error(model_name, 0)

    st.metric(f"Predicted demand at {fc.period_label(period)}, {long_date(date)}", mw(preds[model_name]))
    st.caption(f"{MODEL_LABELS[model_name]}. If your inputs are right, 8 in 10 actual values should fall between "
               f"{mw(preds[model_name] + error['low'])} and {mw(preds[model_name] + error['high'])}.")
    st.dataframe(pd.DataFrame({"Model": [MODEL_LABELS[n] for n in preds], "Prediction (MW)": preds.values()}),
                 hide_index=True, column_config={"Prediction (MW)": st.column_config.NumberColumn(format="%,.0f")})
    st.caption("Yesterday's average demand only affects MLR. The other three models do not use it.")


# ---------------------------------------------------------------- tab 3: accuracy

def accuracy_tab():
    def score_table(period):
        rows = {MODEL_LABELS[n]: r[period] for n, r in results["models"].items()}
        rows["Benchmark: same as yesterday"] = results["benchmark"][period]
        t = pd.DataFrame(rows).T.sort_values("RMSE")
        return t.rename_axis("Model").rename(columns={"RMSE": "RMSE (MW)", "MAE": "MAE (MW)", "R2": "R²", "MAPE": "MAPE (%)"})

    score_format = {"RMSE (MW)": "{:,.0f}", "MAE (MW)": "{:,.0f}", "R²": "{:.3f}", "MAPE (%)": "{:.1f}"}

    st.subheader("Hold-out test from the notebooks")
    st.write(f"Trained on {short_date(results['train_start'])} to {short_date(results['train_end'])}, "
             f"tested on {short_date(results['test_start'])} to {short_date(results['test_end'])}.")
    st.table(score_table("test").style.format(score_format))

    st.subheader("Newer days, added after the notebooks")
    new = score_table("new")
    st.write(f"The same models on {short_date(results['new_start'])} to {short_date(results['new_end'])}, "
             f"which the notebooks never used. {new.index[0]} did best here. "
             "This period is short, so it does not overturn the hold-out result.")
    st.table(new.style.format(score_format))

    st.subheader("How errors grow further ahead")
    st.write("Average miss (MAE, MW). The tests above use the wind and solar recorded on the day. "
             "A real forecast has to estimate them, and past the first day it also builds on its own predictions.")
    horizon = {"Wind and solar known": {}}
    for name, r in results["models"].items():
        horizon["Wind and solar known"][MODEL_LABELS[name]] = r["recorded_weather"]["MAE"]
        for h in r["by_days_ahead"]:
            label = "Next day" if h["to"] == 1 else f"{h['from']} to {h['to']} days ahead"
            horizon.setdefault(label, {})[MODEL_LABELS[name]] = h["MAE"]
    st.table(pd.DataFrame(horizon).rename_axis("Model").style.format("{:,.0f}"))

    st.subheader("What the models do not know")
    st.markdown(
        "- **Weather:** there is no temperature or cloud input, so cold snaps can be missed.\n"
        "- **December:** training covers January to early September, so Christmas demand is untested.\n"
        "- **Peaks:** every model under-forecast the daily peak on average in the hold-out test. "
        "Allow for that if you use the peak figure.")


# ---------------------------------------------------------------- page

st.title("GB electricity demand forecast")
st.write("Predicts National Demand, the power Great Britain's transmission system must supply, for every half-hour of a day.")

tab_day, tab_single, tab_accuracy = st.tabs(["Forecast a day", "Try one half-hour", "How accurate is it?"])
with tab_day:
    forecast_tab()
with tab_single:
    single_tab()
with tab_accuracy:
    accuracy_tab()
