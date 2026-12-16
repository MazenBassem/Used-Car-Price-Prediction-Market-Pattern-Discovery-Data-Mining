import base64
import json
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "final_catboost.cbm"
DATA_PATH = ROOT / "data" / "processed" / "data1_cleaned.csv"

CAT_COLUMNS = ["brand", "model", "transmission", "fuel_type"]
NUM_COLUMNS = ["year", "mileage", "engine_size", "tax", "mpg"]

# Shown in the interface. Update these if you retrain the model.
EVAL = {"mae": 1060, "holdout": 19527}

# Palette: British racing green, chrome, and UK number-plate yellow.
HERO_BG = "#102A22"


# ---------------------------------------------------------------- data + model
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
    info = {
        "transmissions": sorted(data["transmission"].dropna().unique().tolist()),
        "fuel_types": sorted(data["fuel_type"].dropna().unique().tolist()),
        "year_min": int(data["year"].min()),
        "year_max": int(data["year"].max()),
        "price_stats": {},
    }
    # Per-brand price context, only if the cleaned file keeps the price column.
    if "price" in data.columns:
        stats = data.groupby("brand")["price"].agg(
            low=lambda s: s.quantile(0.05),
            median="median",
            high=lambda s: s.quantile(0.95),
        )
        info["price_stats"] = stats.round(0).to_dict("index")
    return brands, info


# --------------------------------------------------------------------- helpers
def default_index(options, preferred):
    return options.index(preferred) if preferred in options else 0


def flat(markup):
    """Markdown treats indented or blank-line-separated HTML as code, so flatten it."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def html(markup):
    st.markdown(flat(markup), unsafe_allow_html=True)


def data_uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def car_svg():
    """Side-on hatchback in chrome line art, headlight beam in plate yellow."""
    import math

    def wheel(cx):
        spokes = "".join(
            f'<line x1="{cx}" y1="160" '
            f'x2="{cx + 15 * math.cos(math.radians(a)):.1f}" '
            f'y2="{160 + 15 * math.sin(math.radians(a)):.1f}" '
            f'stroke="#C9D3CE" stroke-width="3" stroke-linecap="round"/>'
            for a in range(-90, 270, 72)
        )
        return (
            f'<circle cx="{cx}" cy="160" r="42" fill="{HERO_BG}"/>'
            f'<circle cx="{cx}" cy="160" r="32" fill="{HERO_BG}" stroke="#C9D3CE" stroke-width="5"/>'
            f'<circle cx="{cx}" cy="160" r="17" stroke="#C9D3CE" stroke-width="2.5"/>'
            f'{spokes}'
            f'<circle cx="{cx}" cy="160" r="4" fill="#C9D3CE"/>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 196" fill="none">
<defs>
<linearGradient id="beam" x1="0" y1="0" x2="1" y2="0">
<stop offset="0" stop-color="#F5C518" stop-opacity=".38"/>
<stop offset="1" stop-color="#F5C518" stop-opacity="0"/>
</linearGradient>
</defs>
<polygon points="552,124 720,82 720,174" fill="url(#beam)"/>
<path d="M96 158 L96 124 C96 114 102 108 112 106 L176 52 L330 48 C368 48 396 66 420 98 L506 112 C534 116 552 126 554 142 L554 158 Z" stroke="#C9D3CE" stroke-width="3.5" stroke-linejoin="round"/>
<path d="M138 100 L182 62 L328 58 C358 58 380 74 398 100 Z" stroke="#C9D3CE" stroke-width="3" stroke-linejoin="round"/>
<path d="M252 60 L252 156" stroke="#C9D3CE" stroke-width="2.5"/>
<path d="M214 114 L234 114" stroke="#C9D3CE" stroke-width="3" stroke-linecap="round"/>
<path d="M522 118 L546 126" stroke="#F5C518" stroke-width="5" stroke-linecap="round"/>
{wheel(190)}
{wheel(450)}
</svg>"""


def range_block(estimate, stats, brand):
    low, median, high = stats["low"], stats["median"], stats["high"]
    position = min(max((estimate - low) / max(high - low, 1), 0.0), 1.0) * 100
    diff = estimate / median - 1 if median else 0.0
    if abs(diff) < 0.01:
        compare = f"In line with the median {escape(brand)} listing (£{median:,.0f})."
    else:
        direction = "above" if diff > 0 else "below"
        compare = (
            f"About {abs(diff):.0%} {direction} the median {escape(brand)} "
            f"listing (£{median:,.0f})."
        )
    return f"""
    <div class="range">
    <div class="range-title">Where it sits among {escape(brand)} listings</div>
    <div class="track"><div class="marker" style="left:{position:.1f}%"></div></div>
    <div class="range-ends"><span>£{low:,.0f}</span><span>£{high:,.0f}</span></div>
    <div class="range-note">{compare}</div>
    </div>
    """


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@600;700&display=swap');
:root{
--bg:#0A1A15; --panel:#102A22; --field:#0C211B; --line:#24483B;
--text:#EAF1EC; --muted:#93AEA2; --chrome:#C9D3CE;
--plate:#F5C518; --plate-ink:#14130A;
}
.stApp{font-family:'Barlow',system-ui,sans-serif;}
.stApp button, .stApp input, .stApp textarea{font-family:'Barlow',system-ui,sans-serif;}
#MainMenu, footer{visibility:hidden;}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1160px;padding-top:2.2rem;padding-bottom:3rem;}

.hero{position:relative;overflow:hidden;background:#102A22;border:1px solid var(--line);border-radius:6px;margin-bottom:1.4rem;}
.hero-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);align-items:end;gap:1rem;padding:2.4rem 2.4rem 0;}
.hero-copy{padding-bottom:2.2rem;}
.hero-title{font-family:'Barlow Condensed','Arial Narrow',sans-serif;font-weight:700;font-size:clamp(2.5rem,5.2vw,4.2rem);line-height:.95;color:var(--text);margin:0 0 .9rem;}
.hero-copy p{color:var(--muted);font-size:1.05rem;line-height:1.5;max-width:27rem;margin:0;}
.hero-car img{display:block;width:100%;animation:drive-in 1.1s cubic-bezier(.16,.8,.24,1) both;}
.road{position:relative;height:18px;background:var(--bg);border-top:1px solid var(--line);}
.road:after{content:"";position:absolute;left:0;right:0;top:8px;height:2px;background:repeating-linear-gradient(90deg,var(--chrome) 0 28px,transparent 28px 64px);opacity:.45;}
@keyframes drive-in{from{transform:translateX(-45%);opacity:0;}to{transform:none;opacity:1;}}
@media (prefers-reduced-motion:reduce){.hero-car img{animation:none;}}
@media (max-width:820px){.hero-grid{grid-template-columns:1fr;padding:1.6rem 1.4rem 0;}.hero-copy{padding-bottom:0;}}

[class*="st-key-panel_"]{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:1.1rem 1.3rem .6rem;}
.panel-title{font-family:'Barlow Condensed','Arial Narrow',sans-serif;font-weight:600;font-size:1.45rem;color:var(--chrome);margin:0 0 .5rem;}
[data-testid="stWidgetLabel"] p{color:var(--muted)!important;font-size:.88rem!important;font-weight:500!important;}
div[data-baseweb="select"]>div, div[data-baseweb="base-input"], div[data-baseweb="input"]{background:var(--field)!important;border-color:var(--line)!important;border-radius:4px!important;}

.result{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:1.4rem 1.5rem 1.2rem;margin-bottom:.8rem;}
.result-label{color:var(--muted);font-size:.9rem;font-weight:500;margin-bottom:.6rem;}
.plate{display:flex;align-items:stretch;background:var(--plate);color:var(--plate-ink);border:3px solid #0B0B07;border-radius:8px;overflow:hidden;box-shadow:0 10px 28px rgba(0,0,0,.4);}
.plate-band{display:flex;align-items:center;justify-content:center;background:#0B3A8F;color:#fff;font-weight:600;font-size:.95rem;padding:0 .8rem;}
.plate-price{flex:1;text-align:center;font-family:'Barlow Condensed','Arial Narrow',sans-serif;font-weight:700;font-size:clamp(2.8rem,5vw,4.4rem);line-height:1;padding:.55rem .8rem .5rem;font-variant-numeric:tabular-nums;letter-spacing:.01em;}
.result-car{color:var(--text);font-size:1.05rem;font-weight:500;margin:.9rem 0 1rem;}
.range-title{color:var(--muted);font-size:.88rem;font-weight:500;margin-bottom:.55rem;}
.track{position:relative;height:10px;background:var(--field);border:1px solid var(--line);border-radius:2px;background-image:repeating-linear-gradient(90deg,var(--line) 0 2px,transparent 2px 10%);}
.marker{position:absolute;top:-7px;width:5px;height:22px;margin-left:-2px;background:var(--plate);border-radius:1px;box-shadow:0 0 0 2px var(--panel);}
.range-ends{display:flex;justify-content:space-between;color:var(--muted);font-size:.82rem;margin-top:.45rem;font-variant-numeric:tabular-nums;}
.range-note{color:var(--text);font-size:.95rem;margin-top:.7rem;}
.result-note{color:var(--muted);font-size:.9rem;margin:1rem 0 0;padding-top:.9rem;border-top:1px solid var(--line);}
.stDownloadButton button{background:transparent;border:1px solid var(--chrome);color:var(--text);border-radius:4px;}
.stDownloadButton button:hover{border-color:var(--plate);color:var(--plate);}
.footer{margin-top:2.2rem;padding-top:1rem;border-top:1px solid var(--line);color:var(--muted);font-size:.85rem;}
</style>
"""


# ------------------------------------------------------------------------- page
st.set_page_config(
    page_title="Used car price estimator",
    page_icon="🚗",
    layout="wide",
)

html(CSS)
html(
    f"""
    <div class="hero">
    <div class="hero-grid">
    <div class="hero-copy">
    <div class="hero-title">What could your car be worth?</div>
    <p>Choose your car, add its details, and get a price based on nearly 100,000 UK listings.</p>
    </div>
    <div class="hero-car"><img alt="" src="{data_uri(car_svg())}"/></div>
    </div>
    <div class="road"></div>
    </div>
    """
)

try:
    model = load_model()
    brands, info = load_catalog()
except Exception as exc:  # missing file, bad path, version mismatch
    st.error(
        f"Could not load the model or data. Check that "
        f"`{MODEL_PATH.relative_to(ROOT)}` and `{DATA_PATH.relative_to(ROOT)}` "
        f"are committed to the repository. Details: {exc}"
    )
    st.stop()

brand_names = sorted(brands)
transmissions = info["transmissions"]
fuel_types = info["fuel_types"]

left, right = st.columns([1.4, 1], gap="large")

with left:
    with st.container(border=True, key="panel_car"):
        html('<div class="panel-title">Your car</div>')
        c1, c2 = st.columns(2)
        brand = c1.selectbox(
            "Brand", brand_names, index=default_index(brand_names, "Ford")
        )
        models = brands[brand]
        # The key changes with the brand, so the model list always matches it.
        model_name = c2.selectbox(
            "Model", models, index=default_index(models, "Fiesta"), key=f"model_{brand}"
        )
        year = st.slider(
            "Model year",
            info["year_min"],
            info["year_max"],
            min(max(2018, info["year_min"]), info["year_max"]),
        )

    with st.container(border=True, key="panel_use"):
        html('<div class="panel-title">Mileage and fuel</div>')
        c1, c2, c3 = st.columns(3)
        mileage = c1.number_input("Mileage (miles)", min_value=0, value=35000, step=500)
        transmission = c2.selectbox(
            "Transmission", transmissions, index=default_index(transmissions, "Manual")
        )
        fuel_type = c3.selectbox(
            "Fuel type", fuel_types, index=default_index(fuel_types, "Petrol")
        )

    with st.container(border=True, key="panel_specs"):
        html('<div class="panel-title">Engine and running costs</div>')
        c1, c2, c3 = st.columns(3)
        engine_size = c1.number_input(
            "Engine size (litres)", min_value=0.0, max_value=10.0, value=1.0, step=0.1
        )
        tax = c2.number_input("Annual road tax (£)", min_value=0.0, value=150.0, step=10.0)
        mpg = c3.number_input("Fuel economy (UK mpg)", min_value=0.1, value=60.1, step=0.1)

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
estimate = max(float(model.predict(frame)[0]), 0.0)

with right:
    stats = info["price_stats"].get(brand)
    range_html = range_block(estimate, stats, brand) if stats else ""
    html(
        f"""
        <div class="result">
        <div class="result-label">Estimated listing price</div>
        <div class="plate"><div class="plate-band">UK</div><div class="plate-price">£{estimate:,.0f}</div></div>
        <div class="result-car">{int(year)} {escape(brand)} {escape(str(model_name))}, {int(mileage):,} miles</div>
        {range_html}
        <p class="result-note">On average the model is off by about £{EVAL["mae"]:,} on cars it has not seen.</p>
        </div>
        """
    )
    st.download_button(
        "Download estimate",
        data=json.dumps(
            {"vehicle": car, "estimated_price_GBP": round(estimate, 2)}, indent=2
        ),
        file_name="car_price_estimate.json",
        mime="application/json",
        use_container_width=True,
    )
    st.caption(
        "Historical UK estimate. Current market conditions and individual vehicle "
        "condition may change its value."
    )
    with st.expander("About this model"):
        st.write(
            f"The evaluation model averaged £{EVAL['mae']:,} absolute error on "
            f"{EVAL['holdout']:,} held-out listings."
        )
        st.write(
            f"The sample covers {len(brand_names)} brands and model years "
            f"{info['year_min']} to {info['year_max']}. All prices are in GBP."
        )

html(
    """
    <div class="footer">Mazen Bassem · 9021 &nbsp;|&nbsp; Adham Ahmed · 8640 &nbsp;|&nbsp; Hazem Hassan · 8619 &nbsp;|&nbsp; Eyad Ahmed · 9073</div>
    """
)
