"""Streamlit interface for CarVanta price estimates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from carvanta.data import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    DATA_YEAR,
    FEATURE_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    TRAIN_PATH,
    load_training_data,
)
from carvanta.predict import MODEL_PATH, load_model, predict_batch, predict_prices  # noqa: E402


st.set_page_config(
    page_title="CarVanta | Used-Car Price Estimates",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the trained price model...")
def cached_model() -> dict:
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def cached_training_data() -> pd.DataFrame:
    return load_training_data(TRAIN_PATH)


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def build_car_form(metadata: dict) -> pd.DataFrame:
    category_options = metadata.get("categories", {})
    numeric_options = metadata.get("numeric", {})
    values: dict[str, object] = {}
    left, right = st.columns(2)

    categorical_labels = {
        "Maker": "Maker",
        "model": "Model",
        "Location": "City / location",
        "Owner Type": "Owner type",
        "body_type": "Body type",
        "transmission": "Transmission",
        "fuel_type": "Fuel type",
    }
    for index, column in enumerate(CATEGORICAL_COLUMNS):
        options = category_options.get(column, [])
        with (left if index % 2 == 0 else right):
            if options:
                choices = ["Not specified", *options]
                selected = st.selectbox(categorical_labels[column], choices, key=f"car_{column}")
                values[column] = np.nan if selected == "Not specified" else selected
            else:
                values[column] = st.text_input(categorical_labels[column], key=f"car_{column}") or np.nan

    numeric_labels = {
        "Distance": ("Distance driven (km)", 1000.0),
        "engine_displacement": ("Engine displacement (cc)", 50.0),
        "engine_power": ("Engine power", 1.0),
        "Vroom Audit Rating": ("Vroom audit rating", 1.0),
        "door_count": ("Number of doors", 1.0),
        "seat_count": ("Number of seats", 1.0),
    }
    st.markdown("#### Vehicle specifications")
    age_metadata = numeric_options.get("Age of car", {"min": 0, "max": 50, "default": 10})
    age_min = int(np.floor(age_metadata["min"]))
    age_max = int(np.ceil(age_metadata["max"]))
    age_default = int(np.clip(round(age_metadata["default"]), age_min, age_max))
    with left:
        age = st.slider(
            "Car age (years)",
            min_value=age_min,
            max_value=age_max,
            value=age_default,
            key="car_age",
        )
    values["Age of car"] = age
    values["manufacture_year"] = DATA_YEAR - age

    for index, column in enumerate(numeric_labels):
        metadata_values = numeric_options.get(column, {"min": 0.0, "max": 100.0, "default": 0.0})
        low = float(metadata_values["min"])
        high = float(metadata_values["max"])
        default = float(np.clip(metadata_values["default"], low, high))
        label, step = numeric_labels[column]
        with (left if index % 2 == 0 else right):
            values[column] = st.number_input(
                label,
                min_value=float(np.floor(low)),
                max_value=float(np.ceil(high)),
                value=float(default),
                step=step,
                key=f"car_{column}",
            )
    return pd.DataFrame([{column: values[column] for column in FEATURE_COLUMNS}])


def show_price_estimate(bundle: dict) -> None:
    st.subheader("Estimate a car's value")
    st.write("Enter the vehicle details below to get an estimated market price.")
    with st.form("single_car_form"):
        car = build_car_form(bundle["metadata"])
        submitted = st.form_submit_button("Estimate price", type="primary", use_container_width=True)
    if submitted:
        estimate = float(predict_prices(bundle, car)[0])
        lower, upper = estimate * 0.95, estimate * 1.05
        st.success("Price estimate is ready")
        col1, col2 = st.columns(2)
        col1.metric("Estimated price", format_inr(estimate))
        col2.metric("Indicative range", f"{format_inr(lower)} - {format_inr(upper)}")
        st.caption("The range is a simple ±5% guide, not a statistical confidence interval.")


def show_batch_predictions(bundle: dict) -> None:
    st.subheader("Price multiple cars")
    st.write("Upload a CSV with the same vehicle feature columns as the supplied test data.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="batch_upload")
    if uploaded is None:
        st.caption("The output will contain the car ID and its predicted Price.")
        return

    try:
        batch = pd.read_csv(uploaded)
        if ID_COLUMN not in batch.columns:
            st.error(f"The uploaded CSV needs an `{ID_COLUMN}` column.")
            return
        missing = sorted(set(FEATURE_COLUMNS).difference(column.strip() for column in batch.columns))
        if missing:
            st.error("Missing required feature columns: " + ", ".join(missing))
            return
        st.caption(f"Ready to predict {len(batch):,} cars.")
        if st.button("Predict uploaded cars", type="primary", key="batch_predict"):
            result = predict_batch(bundle, batch)
            st.dataframe(result.head(20), use_container_width=True, hide_index=True)
            csv_bytes = result.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download predictions CSV",
                data=csv_bytes,
                file_name="carvanta_predictions.csv",
                mime="text/csv",
            )
    except Exception as exc:  # Surface user data errors without crashing the app.
        st.error(f"Could not read or predict this CSV: {exc}")


def show_market_insights() -> None:
    st.subheader("Explore the training data")
    try:
        data = cached_training_data()
    except Exception as exc:
        st.error(f"Could not load the training data: {exc}")
        return

    first, second, third = st.columns(3)
    first.metric("Cars in training data", f"{len(data):,}")
    second.metric("Median listed price", format_inr(float(data[TARGET_COLUMN].median())))
    third.metric("Car makers", f"{data['Maker'].nunique():,}")

    age_prices = (
        data.groupby("Age of car", as_index=False, observed=True)[TARGET_COLUMN]
        .median()
        .rename(columns={TARGET_COLUMN: "Median price"})
        .sort_values("Age of car")
    )
    distance_values = data["Distance"].dropna()
    if len(distance_values) > 10:
        bins = pd.qcut(distance_values, q=20, duplicates="drop")
        distance_prices = (
            data.loc[distance_values.index]
            .assign(_distance_band=bins)
            .groupby("_distance_band", observed=True)
            .agg(Distance=("Distance", "median"), **{"Median price": (TARGET_COLUMN, "median")})
            .reset_index(drop=True)
            .sort_values("Distance")
        )
    else:
        distance_prices = pd.DataFrame(columns=["Distance", "Median price"])

    col_age, col_distance = st.columns(2)
    with col_age:
        st.markdown("**Price by car age**")
        st.line_chart(age_prices, x="Age of car", y="Median price")
    with col_distance:
        st.markdown("**Price by distance driven**")
        if distance_prices.empty:
            st.info("Not enough mileage records to chart.")
        else:
            st.line_chart(distance_prices, x="Distance", y="Median price")
    st.caption("Charts show median prices in the supplied training data; they are descriptive, not causal.")


def main() -> None:
    st.title("CarVanta")
    st.markdown("#### A data-driven starting point for used-car prices in India")
    st.write(
        "Estimate a car's price from its age, distance driven, specifications, and location. "
        "Model estimates are guides and should be considered alongside a vehicle inspection."
    )

    if not MODEL_PATH.exists():
        st.info("The model has not been trained yet. Run `python -m carvanta.train` from the project folder.")
        show_market_insights()
        return

    try:
        bundle = cached_model()
    except Exception as exc:
        st.error(f"Could not load the trained model: {exc}")
        return

    selected = bundle["metadata"].get("selected_models", [])
    if selected:
        st.caption("Model: " + " + ".join(name.replace("_", " ").title() for name in selected))
    tab_estimate, tab_batch, tab_insights = st.tabs(
        ["Single estimate", "Batch predictions", "Market insights"]
    )
    with tab_estimate:
        show_price_estimate(bundle)
    with tab_batch:
        show_batch_predictions(bundle)
    with tab_insights:
        show_market_insights()


if __name__ == "__main__":
    main()
