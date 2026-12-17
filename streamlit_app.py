"""Streamlit interface for the used-car price prediction model."""
import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/final_catboost.cbm"
DATA_PATH = ROOT / "data/processed/data1_cleaned.csv"
CATEGORICAL_FEATURES = ["brand", "model", "transmission", "fuel_type"]
NUMERIC_FEATURES = ["year", "mileage", "engine_size", "tax", "mpg"]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))
    return model


def predict(car, model):
    data = load_data()
    brands = {
        brand: set(rows["model"].unique())
        for brand, rows in data.groupby("brand")
    }
    if car.get("brand") not in brands or car.get("model") not in brands[car["brand"]]:
        raise ValueError("Select a supported brand and model.")

    for key in ("transmission", "fuel_type"):
        if car.get(key) not in data[key].dropna().unique():
            raise ValueError(f"Select a supported {key}.")

    for key in NUMERIC_FEATURES:
        value = car.get(key)
        if key == "engine_size" and value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Enter a valid number for {key}.")
        if value < 0:
            raise ValueError(f"{key} must be zero or more.")

    if not 1970 <= car["year"] <= 2020 or int(car["year"]) != car["year"]:
        raise ValueError("Enter a model year between 1970 and 2020.")
    if car["mpg"] <= 0 or (
        car["engine_size"] is not None
        and not 0 < car["engine_size"] <= 10
    ):
        raise ValueError("Fuel economy and engine size must be positive.")

    frame = pd.DataFrame([car])[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype(float)
    estimated_price = float(model.predict(frame)[0])
    return {"vehicle": car, "estimated_price_GBP": round(estimated_price, 2)}


st.set_page_config(page_title="Used Car Price", page_icon="🚘", layout="wide")
data = load_data()
model = load_model()
catalog = {
    "brands": {
        brand: sorted(rows["model"].dropna().unique().tolist())
        for brand, rows in data.groupby("brand")
    },
    "transmission": sorted(data["transmission"].dropna().unique().tolist()),
    "fuel_type": sorted(data["fuel_type"].dropna().unique().tolist()),
}

st.caption("UK USED-CAR PRICES")
st.title("What could your car be worth?")
st.write("Enter the vehicle details for an estimate from your trained CatBoost model.")

form_column, result_column = st.columns([1.5, 1], gap="large")
with form_column:
    st.subheader("Vehicle details")
    brand_options = list(catalog["brands"])
    default_brand = "Ford" if "Ford" in brand_options else brand_options[0]
    brand = st.selectbox("Brand", brand_options, index=brand_options.index(default_brand))
    model_options = catalog["brands"][brand]
    default_model = "Fiesta" if "Fiesta" in model_options else model_options[0]

    with st.form("vehicle_details"):
        vehicle_model = st.selectbox(
            "Model", model_options, index=model_options.index(default_model)
        )
        first_column, second_column = st.columns(2)
        with first_column:
            year = st.number_input(
                "Model year", min_value=1970, max_value=2020, value=2018, step=1
            )
            mileage = st.number_input(
                "Mileage (miles)", min_value=0, value=35000, step=1000
            )
            transmission_options = catalog["transmission"]
            default_transmission = (
                "Manual" if "Manual" in transmission_options else transmission_options[0]
            )
            transmission = st.selectbox(
                "Transmission",
                transmission_options,
                index=transmission_options.index(default_transmission),
            )
        with second_column:
            fuel_type_options = catalog["fuel_type"]
            default_fuel_type = (
                "Petrol" if "Petrol" in fuel_type_options else fuel_type_options[0]
            )
            fuel_type = st.selectbox(
                "Fuel type",
                fuel_type_options,
                index=fuel_type_options.index(default_fuel_type),
            )
            engine_size = st.number_input(
                "Engine size (litres)",
                min_value=0.1,
                max_value=10.0,
                value=1.0,
                step=0.1,
            )
            tax = st.number_input(
                "Annual road tax (£)", min_value=0.0, value=150.0, step=1.0
            )
        mpg = st.number_input(
            "Fuel economy (UK mpg)", min_value=0.1, value=60.1, step=0.1
        )
        submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    car = {
        "brand": brand,
        "model": vehicle_model,
        "year": year,
        "mileage": mileage,
        "transmission": transmission,
        "fuel_type": fuel_type,
        "engine_size": engine_size,
        "tax": tax,
        "mpg": mpg,
    }
    try:
        st.session_state["estimate"] = predict(car, model)
        st.session_state.pop("estimate_error", None)
    except ValueError as error:
        st.session_state.pop("estimate", None)
        st.session_state["estimate_error"] = str(error)

with result_column:
    st.subheader("Estimated listing price")
    if error := st.session_state.get("estimate_error"):
        st.error(error)
    elif result := st.session_state.get("estimate"):
        vehicle = result["vehicle"]
        st.metric(
            "Estimated price",
            f"£{result['estimated_price_GBP']:,.0f}",
        )
        st.write(
            f"{vehicle['year']} {vehicle['brand']} {vehicle['model']} · "
            f"{vehicle['mileage']:,} miles"
        )
        st.download_button(
            "Download estimate",
            data=json.dumps(result, indent=2),
            file_name="car_price_estimate.json",
            mime="application/json",
            type="primary",
        )
    else:
        st.write("Your estimate will appear here.")

    st.divider()
    st.caption(
        "Historical UK estimate. Current market conditions and individual vehicle "
        "condition may change its value."
    )
    with st.expander("Model and evaluation"):
        st.write(
            "The evaluation model averaged £1,060 absolute error on 19,527 "
            "held-out listings. The deployed model was then fitted on all "
            "97,711 rows."
        )
        st.caption(
            "The sample covers nine brands and model years through 2020. "
            "All prices are in GBP."
        )

st.divider()
st.caption(
    "Mazen Bassem · 9021  |  Adham Ahmed · 8640  |  Hazem Hassan · 8619  |  "
    "Eyad Ahmed · 9073"
)
