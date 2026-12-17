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
HERO_BG = "#171717"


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


def car_image_uri():
    image_path = ROOT / "assets" / "car_hero.png"
    return "data:image/png;base64," + base64.b64encode(image_path.read_bytes()).decode()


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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#101010;--panel:#191919;--panel2:#202020;--line:#2b2b2b;--text:#f4f4f6;--muted:#929298;--purple:#9565f5;--purple2:#7142d9;--mint:#38d6b0;--gold:#e8cb64;}
html,body,[class*="css"]{font-family:Inter,system-ui,sans-serif!important;}
.stApp{background:radial-gradient(ellipse at 50% -20%,#252020 0%,#111 52%,#0d0d0d 100%);color:var(--text);}
#MainMenu,footer{visibility:hidden;}[data-testid="stHeader"]{background:transparent;height:0;}
.block-container{max-width:1500px;padding:1.25rem 1.5rem 2rem;}
section[data-testid="stSidebar"]{background:#151515;border-right:1px solid #292929;min-width:220px!important;}
section[data-testid="stSidebar"]>div{padding:1.5rem 1rem;}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#aaa;font-size:.9rem;}
.brandmark{display:flex;align-items:center;gap:10px;font-size:1.35rem;font-weight:800;color:#fff;margin:.25rem 0 2rem;}
.brandmark span{display:inline-flex;width:30px;height:30px;align-items:center;justify-content:center;border-radius:9px;background:linear-gradient(135deg,#a981ff,#7043d7);font-size:1.1rem;}
.navitem{padding:11px 13px;margin:5px 0;border-radius:9px;color:#a5a5aa;font-size:.88rem;}
.navitem.active{background:linear-gradient(100deg,#8c5be9,#7650cf);color:white;box-shadow:0 5px 18px #7747ce44;}
.profilebox{margin-top:2rem;padding:12px;background:#222;border:1px solid #303030;border-radius:10px;color:#eee;font-size:.82rem;}
.topbar{display:flex;align-items:center;justify-content:space-between;margin:0 0 1.1rem;padding:.2rem 0 .7rem;border-bottom:1px solid #262626;}
.topbar-title{font-size:1.1rem;font-weight:700;color:#f5f5f7;}
.searchpill{background:#242424;border:1px solid #303030;border-radius:24px;padding:9px 16px;color:#929298;width:245px;font-size:.75rem;}
.section-card{background:linear-gradient(145deg,#1c1c1c,#171717);border:1px solid #2c2c2c;border-radius:14px;padding:16px 18px;box-shadow:0 8px 22px #0003;height:100%;}
.metric-label{color:#aaa;font-size:.78rem;margin-bottom:12px;display:flex;align-items:center;justify-content:space-between;}
.metric-value{font-size:1.8rem;letter-spacing:-.04em;font-weight:700;color:#f7f7f8;margin-bottom:4px;}
.metric-note{font-size:.69rem;color:#8f8f96;}
.badge{border-radius:20px;padding:3px 7px;font-size:.65rem;font-weight:700;background:#174b3e;color:#50dfb7;}
.spark{height:42px;margin-top:12px;opacity:.9;}
.car-card{height:100%;min-height:345px;position:relative;overflow:hidden;background:linear-gradient(160deg,#1d1d1d,#141414);border:1px solid #383838;border-radius:15px;padding:17px 16px;}
.car-card-title{font-size:.92rem;font-weight:600;color:#f3f3f5;}
.car-stage{height:175px;display:flex;align-items:center;justify-content:center;position:relative;margin-top:3px;}
.car-stage img{width:100%;max-width:380px;object-fit:contain;filter:drop-shadow(0 14px 14px #000b);}
.car-watermark{position:absolute;bottom:4px;left:0;right:0;text-align:center;font-size:3rem;font-weight:800;letter-spacing:.07em;color:#ffffff0b;pointer-events:none;}
.feature-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:9px;}
.feature{background:#252525;border:1px solid #303030;border-radius:9px;text-align:center;padding:11px 4px;color:#b8b8bd;font-size:.67rem;}
.feature b{display:block;color:#f1f1f2;font-size:.88rem;margin-bottom:5px;}
.map-card{background:linear-gradient(145deg,#1c1c1c,#171717);border:1px solid #2c2c2c;border-radius:14px;padding:16px 18px;min-height:205px;}
.map-title{font-weight:600;font-size:.92rem;margin-bottom:8px;}
.regionline{display:flex;gap:13px;flex-wrap:wrap;color:#b7b7bc;font-size:.65rem;margin-bottom:8px;}
.regionline span{white-space:nowrap;}
.map-art{height:115px;position:relative;overflow:hidden;border-radius:9px;background:radial-gradient(ellipse at 50% 55%,#33352b 0%,#22231e 38%,#171717 72%);}
.map-art:before{content:"";position:absolute;inset:0;background-image:radial-gradient(#9c9a6b 1px,transparent 1.4px);background-size:7px 7px;opacity:.27;clip-path:polygon(4% 35%,20% 18%,34% 25%,42% 5%,57% 19%,73% 9%,96% 30%,88% 70%,70% 84%,52% 72%,39% 94%,20% 77%,8% 62%);}
.pin{position:absolute;color:#ff766d;font-size:1rem;text-shadow:0 2px 5px #000;}
[data-testid="stVerticalBlockBorderWrapper"]{background:#191919!important;border:1px solid #303030!important;border-radius:13px!important;}
.panel-title{font-size:1rem;font-weight:650;color:#f1f1f3;margin:0 0 .8rem;}
[data-testid="stWidgetLabel"] p{color:#aaa!important;font-size:.8rem!important;font-weight:500!important;}
div[data-baseweb="select"]>div,div[data-baseweb="base-input"],div[data-baseweb="input"]{background:#242424!important;border-color:#363636!important;border-radius:8px!important;}
.stNumberInput input,.stSelectbox input{color:#f5f5f5!important;}
.result{background:linear-gradient(145deg,#211c2b,#19171e);border:1px solid #44365d;border-radius:14px;padding:1.25rem;margin-bottom:.8rem;}
.result-label{color:#b5a8d2;font-size:.8rem;margin-bottom:.6rem;}
.plate{display:flex;align-items:stretch;background:#24212b;color:#fff;border:1px solid #51416e;border-radius:9px;overflow:hidden;box-shadow:0 8px 25px #0004;}
.plate-band{display:flex;align-items:center;justify-content:center;background:#7951c9;color:#fff;font-weight:700;font-size:.85rem;padding:0 .8rem;}
.plate-price{flex:1;text-align:center;font-size:2.4rem;font-weight:800;line-height:1;padding:.6rem;font-variant-numeric:tabular-nums;}
.result-car{color:#eee;font-size:.9rem;font-weight:500;margin:.8rem 0;}
.range-title{color:#aaa;font-size:.78rem;margin-bottom:.55rem;}.track{position:relative;height:8px;background:#332b40;border-radius:8px;}.marker{position:absolute;top:-5px;width:4px;height:18px;margin-left:-2px;background:#ad8aff;border-radius:3px;}.range-ends{display:flex;justify-content:space-between;color:#aaa;font-size:.75rem;margin-top:.45rem;}.range-note{color:#ddd;font-size:.8rem;margin-top:.6rem;}.result-note{color:#aaa;font-size:.78rem;margin:1rem 0 0;padding-top:.8rem;border-top:1px solid #40364d;}
.stDownloadButton button{background:linear-gradient(100deg,#8b5ce6,#7048c8)!important;border:0!important;color:#fff!important;border-radius:8px!important;font-weight:600!important;}
.stDownloadButton button:hover{filter:brightness(1.12);}
.footer{margin-top:1.8rem;padding-top:1rem;border-top:1px solid #2b2b2b;color:#777;font-size:.75rem;}
@media(max-width:900px){.block-container{padding:.8rem;}.car-card{margin-top:1rem;}.searchpill{display:none;}}
</style>
"""


# ------------------------------------------------------------------------- page
st.set_page_config(page_title="FoCar | Used Car Price Intelligence", page_icon="🚘", layout="wide")
html(CSS)

with st.sidebar:
    html('<div class="brandmark"><span>✦</span> FoCar</div>')
    html('<div class="navitem active">▦ &nbsp; Dashboard</div><div class="navitem">▥ &nbsp; Statistics</div><div class="navitem">🚘 &nbsp; Car Listing</div><div class="navitem">♧ &nbsp; Customers</div><div class="navitem">▤ &nbsp; Transactions</div><div class="navitem">▧ &nbsp; Messages</div><br><hr style="border-color:#303030"><div class="navitem">ⓘ &nbsp; Help Request</div><div class="navitem">⚙ &nbsp; Settings</div><div class="profilebox">◉ &nbsp; Mazen Bassem<br><small style="color:#999;margin-left:23px">Administrator</small></div>')

html('<div class="topbar"><div class="topbar-title">Dashboard Overview</div><div class="searchpill">⌕ &nbsp; Search your car details...　　　　　　　　　⌘ K</div><div style="color:#aaa;font-size:1.1rem">▣　♧</div></div>')

try:
    model = load_model()
    brands, info = load_catalog()
except Exception as exc:
    st.error(f"Could not load the model or data. Check that `{MODEL_PATH.relative_to(ROOT)}` and `{DATA_PATH.relative_to(ROOT)}` are available. Details: {exc}")
    st.stop()

brand_names = sorted(brands)
transmissions = info["transmissions"]
fuel_types = info["fuel_types"]

# Dashboard overview cards
m1, m2, m3 = st.columns([1, 1, 1.35], gap="medium")
with m1:
    html(f'''<div class="section-card"><div class="metric-label">Model accuracy <span class="badge">● Evaluated</span></div><div class="metric-value">£{EVAL["mae"]:,}</div><div class="metric-note">Mean absolute error on unseen cars</div><svg class="spark" viewBox="0 0 300 45" preserveAspectRatio="none"><path d="M0 29 C25 34 35 8 60 18 S95 39 120 22 S155 8 180 23 S220 35 245 17 S280 20 300 5" fill="none" stroke="#35d5ad" stroke-width="2.5"/></svg></div>''')
with m2:
    html(f'''<div class="section-card"><div class="metric-label">Test listings <span class="badge" style="background:#3b3420;color:#f0d36b">● Holdout</span></div><div class="metric-value">{EVAL["holdout"]:,}</div><div class="metric-note">Listings used for model evaluation</div><svg class="spark" viewBox="0 0 300 45" preserveAspectRatio="none"><path d="M0 12 C25 24 42 38 65 25 S100 4 130 22 S165 38 190 20 S230 7 252 24 S280 28 300 12" fill="none" stroke="#d4bd59" stroke-width="2.5"/></svg></div>''')
with m3:
    html(f'''<div class="car-card"><div class="car-card-title">Featured Car Preview <span style="float:right;color:#a78af1">● Live preview</span></div><div class="car-stage"><img src="{car_image_uri()}" alt="Blue luxury SUV"/><div class="car-watermark">FOCAR</div></div><div class="feature-grid"><div class="feature"><b>✧</b>Price AI</div><div class="feature"><b>⌁</b>Market Data</div><div class="feature"><b>◉</b>Smart Estimate</div></div></div>''')

# Visual market panel, paired with actual project coverage information.
left_map, right_info = st.columns([1.8, 1], gap="medium")
with left_map:
    html(f'''<div class="map-card"><div class="map-title">Market Insights <span style="float:right;color:#a78af1;font-size:.72rem">UK LISTINGS</span></div><div class="regionline"><span>🇬🇧 United Kingdom</span><span>● {len(brand_names)} brands</span><span>● {info["year_min"]}–{info["year_max"]} model years</span></div><div class="map-art"><span class="pin" style="left:20%;top:30%">📍</span><span class="pin" style="left:43%;top:18%">📍</span><span class="pin" style="left:62%;top:48%">📍</span><span class="pin" style="left:78%;top:25%">📍</span><span class="pin" style="left:53%;top:72%">📍</span></div></div>''')
with right_info:
    html(f'''<div class="section-card"><div class="metric-label">Prediction engine <span class="badge">READY</span></div><div class="metric-value" style="font-size:1.55rem">CatBoost</div><div class="metric-note">Regression model for used-car valuation</div><div style="height:14px"></div><div class="metric-label">Dataset coverage</div><div style="font-size:1.05rem;font-weight:650;color:#eee">{len(brand_names)} brands</div><div class="metric-note">Model years {info["year_min"]}–{info["year_max"]} · GBP currency</div><div style="height:13px;border-top:1px solid #303030;margin-top:14px"></div><div class="metric-note">Estimates are based on historical UK listings.</div></div>''')

st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
# Working prediction controls and live result
st.markdown('<div style="font-size:1.1rem;font-weight:700;margin:0 0 12px">Used Car Price Estimator <span style="color:#999;font-size:.75rem;font-weight:400">/ Enter vehicle details to generate an estimate</span></div>', unsafe_allow_html=True)
left, right = st.columns([1.25, 1], gap="medium")
with left:
    with st.container(border=True, key="panel_car"):
        html('<div class="panel-title">🚘 &nbsp; Vehicle details</div>')
        c1, c2 = st.columns(2)
        brand = c1.selectbox("Brand", brand_names, index=default_index(brand_names, "Ford"))
        models = brands[brand]
        model_name = c2.selectbox("Model", models, index=default_index(models, "Fiesta"), key=f"model_{brand}")
        year = st.slider("Model year", info["year_min"], info["year_max"], min(max(2018, info["year_min"]), info["year_max"]))
    with st.container(border=True, key="panel_use"):
        html('<div class="panel-title">⚙ &nbsp; Mileage and fuel</div>')
        c1, c2, c3 = st.columns(3)
        mileage = c1.number_input("Mileage (miles)", min_value=0, value=35000, step=500)
        transmission = c2.selectbox("Transmission", transmissions, index=default_index(transmissions, "Manual"))
        fuel_type = c3.selectbox("Fuel type", fuel_types, index=default_index(fuel_types, "Petrol"))
    with st.container(border=True, key="panel_specs"):
        html('<div class="panel-title">▤ &nbsp; Engine and running costs</div>')
        c1, c2, c3 = st.columns(3)
        engine_size = c1.number_input("Engine size (litres)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        tax = c2.number_input("Annual road tax (£)", min_value=0.0, value=150.0, step=10.0)
        mpg = c3.number_input("Fuel economy (UK mpg)", min_value=0.1, value=60.1, step=0.1)

car = {"brand": brand, "model": model_name, "transmission": transmission, "fuel_type": fuel_type, "year": int(year), "mileage": float(mileage), "engine_size": float(engine_size) if engine_size > 0 else None, "tax": float(tax), "mpg": float(mpg)}
frame = pd.DataFrame([car])[CAT_COLUMNS + NUM_COLUMNS]
frame[NUM_COLUMNS] = frame[NUM_COLUMNS].astype(float)
estimate = max(float(model.predict(frame)[0]), 0.0)

with right:
    stats = info["price_stats"].get(brand)
    range_html = range_block(estimate, stats, brand) if stats else ""
    html(f'''<div class="result"><div class="result-label">✦ &nbsp; Estimated listing price</div><div class="plate"><div class="plate-band">GBP</div><div class="plate-price">£{estimate:,.0f}</div></div><div class="result-car">{int(year)} {escape(brand)} {escape(str(model_name))} · {int(mileage):,} miles</div>{range_html}<p class="result-note">The model's average error is approximately £{EVAL["mae"]:,} on unseen listings.</p></div>''')
    st.download_button("↓  Download estimate", data=json.dumps({"vehicle": car, "estimated_price_GBP": round(estimate, 2)}, indent=2), file_name="car_price_estimate.json", mime="application/json", use_container_width=True)
    st.caption("Historical UK estimate. Current market conditions and individual vehicle condition may change its value.")
    with st.expander("About this model"):
        st.write(f"The evaluation model averaged £{EVAL['mae']:,} absolute error on {EVAL['holdout']:,} held-out listings.")
        st.write(f"The sample covers {len(brand_names)} brands and model years {info['year_min']} to {info['year_max']}. All prices are in GBP.")

html('<div class="footer">FoCar · Used Car Price Intelligence &nbsp; | &nbsp; CatBoost-powered valuation</div>')
