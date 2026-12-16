from pathlib import Path
import json

import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "final_catboost.cbm"
DATA_PATH = ROOT / "data" / "processed" / "data1_cleaned.csv"

CAT_COLUMNS = ["brand", "model", "transmission", "fuel_type"]
NUM_COLUMNS = ["year", "mileage", "engine_size", "tax", "mpg"]


@st.cache_resource
def load_model():
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))
    return model


@st.cache_data
def load_catalog():
    data = pd.read_csv(DATA_PATH)
    brands = {
        brand: sorted(rows["model"].dropna().unique().tolist())
        for brand, rows in data.groupby("brand")
    }
    return (
        brands,
        sorted(data["transmission"].dropna().unique().tolist()),
        sorted(data["fuel_type"].dropna().unique().tolist()),
    )


st.set_page_config(
    page_title="Used Car Price",
    page_icon="🚗",
    layout="wide",
)

brands, transmissions, fuel_types = load_catalog()

st.markdown(
    """
    <style>
    .estimate {font-size: 3rem; font-weight: 800; color: #165c4e;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.caption("UK used-car prices")
st.title("What could your car be worth?")
st.write("Enter the vehicle details for an estimate from the trained CatBoost model.")

left, right = st.columns([1.5, 1], gap="large")

with left:
    with st.form("price_form"):
        brand = st.selectbox("Brand", sorted(brands), index=sorted(brands).index("Ford"))
        model_name = st.selectbox("Model", brands[brand], index=brands[brand].index("Fiesta") if "Fiesta" in brands[brand] else 0)
        year = st.number_input("Model year", min_value=1970, max_value=2020, value=2018, step=1)
        mileage = st.number_input("Mileage (miles)", min_value=0, value=35000, step=100)
        transmission = st.selectbox("Transmission", transmissions, index=transmissions.index("Manual") if "Manual" in transmissions else 0)
        fuel_type = st.selectbox("Fuel type", fuel_types, index=fuel_types.index("Petrol") if "Petrol" in fuel_types else 0)
        engine_size = st.number_input("Engine size (litres)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        tax = st.number_input("Annual road tax (£)", min_value=0.0, value=150.0, step=10.0)
        mpg = st.number_input("Fuel economy (UK mpg)", min_value=0.1, value=60.1, step=0.1)
        submitted = st.form_submit_button("Estimate price", use_container_width=True)

with right:
    st.markdown("### Estimated listing price")
    if submitted:
        car = {
            "brand": brand,
            "model": model_name,
            "transmission": transmission,
            "fuel_type": fuel_type,
            "year": int(year),
            "mileage": float(mileage),
            "engine_size": float(engine_size) if engine_size > 0 else None,
            "tax": float(tax),
            "mpg": float(mpg),
        }
        frame = pd.DataFrame([car])[CAT_COLUMNS + NUM_COLUMNS]
        frame[NUM_COLUMNS] = frame[NUM_COLUMNS].astype(float)
        estimate = float(load_model().predict(frame)[0])
        st.markdown(f'<div class="estimate">£{estimate:,.0f}</div>', unsafe_allow_html=True)
        st.write(f"{int(year)} {brand} {model_name} · {int(mileage):,} miles")
        st.download_button(
            "Download estimate",
            data=json.dumps(
                {"vehicle": car, "estimated_price_GBP": round(estimate, 2)},
                indent=2,
            ),
            file_name="car_price_estimate.json",
            mime="application/json",
        )
    else:
        st.markdown('<div class="estimate">—</div>', unsafe_allow_html=True)
        st.write("Your estimate will appear here.")

    st.divider()
    st.caption(
        "Historical UK estimate. Current market conditions and individual vehicle "
        "condition may change its value."
    )
    with st.expander("Model and evaluation"):
        st.write(
            "The evaluation model averaged £1,060 absolute error on 19,527 held-out listings."
        )
        st.write(
            "The sample covers nine brands and model years through 2020. All prices are in GBP."
        )

st.caption(
    "Mazen Bassem · 9021 | Adham Ahmed · 8640 | Hazem Hassan · 8619 | Eyad Ahmed · 9073"
)
