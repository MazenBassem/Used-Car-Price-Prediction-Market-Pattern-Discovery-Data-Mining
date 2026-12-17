"""Local-only car price interface. Uses the project's existing Python environment."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import math
import os
import sys

import pandas as pd
from catboost import CatBoostRegressor

if "streamlit" in sys.modules:
    raise RuntimeError(
        "local_app/app.py is a standalone HTTP server. Run `python local_app/app.py`, "
        "or run the Streamlit app with `streamlit run streamlit_app.py`."
    )

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/final_catboost.cbm"
CAT = ["brand", "model", "transmission", "fuel_type"]
NUM = ["year", "mileage", "engine_size", "tax", "mpg"]
data = pd.read_csv(ROOT / "data/processed/data1_cleaned.csv")
model = CatBoostRegressor()
model.load_model(str(MODEL_PATH))
catalog = {
    "brands": {brand: sorted(rows.model.unique().tolist()) for brand, rows in data.groupby("brand")},
    "transmission": sorted(data.transmission.dropna().unique().tolist()),
    "fuel_type": sorted(data.fuel_type.dropna().unique().tolist()),
}
PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Used Car Price</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f3f1;color:#163936;font:16px system-ui,sans-serif}
main{max-width:980px;margin:48px auto;padding:0 24px}header{margin-bottom:28px}h1{font-size:40px;letter-spacing:-1.5px;margin:8px 0}
p{line-height:1.6;color:#526764}.label{font-size:13px;font-weight:700;letter-spacing:1px;text-transform:uppercase}
.layout{display:grid;grid-template-columns:1.5fr 1fr;gap:24px}.card{background:white;border:1px solid #dce5e0;border-radius:20px;padding:28px}
form{display:grid;grid-template-columns:1fr 1fr;gap:18px}label{font-size:13px;font-weight:600;display:block}
input,select{width:100%;margin-top:8px;padding:12px;border:1px solid #bccdc6;border-radius:8px;background:#fff;color:#163936;font:inherit}
button{border:0;background:#165c4e;color:white;padding:15px;border-radius:10px;font:600 15px system-ui;cursor:pointer}
button:disabled{opacity:.5}.wide{grid-column:1/-1}#amount{font-size:46px;font-weight:700;letter-spacing:-1.5px;margin:18px 0}
#error{color:#a22525}small{color:#526764;line-height:1.5;display:block}a{color:#165c4e}
details{margin-top:24px}summary{cursor:pointer;font-weight:600}footer{font-size:12px;color:#526764;margin-top:28px;line-height:1.7}
@media(max-width:700px){.layout{grid-template-columns:1fr}h1{font-size:32px}main{margin-top:24px}.card{padding:20px}}
</style>
<main><header><div class="label">UK used-car prices</div><h1>What could your car be worth?</h1>
<p>Enter the vehicle details for an estimate from your trained CatBoost model.</p></header>
<div class="layout"><section class="card"><form id="form">
<label>Brand<select name="brand" id="brand"></select></label>
<label>Model<select name="model" id="model"></select></label>
<label>Model year<input name="year" type="number" min="1970" max="2020" value="2018" required></label>
<label>Mileage (miles)<input name="mileage" type="number" min="0" value="35000" required></label>
<label>Transmission<select name="transmission" id="transmission"></select></label>
<label>Fuel type<select name="fuel_type" id="fuel_type"></select></label>
<label>Engine size (litres)<input name="engine_size" type="number" min="0.1" max="10" step="0.1" value="1.0" placeholder="Leave blank if unknown"></label>
<label>Annual road tax (£)<input name="tax" type="number" min="0" value="150" step="any" required></label>
<label class="wide">Fuel economy (UK mpg)<input name="mpg" type="number" min="0.1" value="60.1" step="any" required></label>
<button class="wide" id="submit">Estimate price</button><div id="error" class="wide" role="alert"></div>
</form></section><aside class="card" aria-live="polite"><div class="label">Estimated listing price</div>
<div id="amount">—</div><p id="description">Your estimate will appear here.</p>
<a id="download" hidden download="car_price_estimate.json">Download estimate</a>
<hr style="border:0;border-top:1px solid #e0e8e3;margin:28px 0">
<small>Historical UK estimate. Current market conditions and individual vehicle condition may change its value.</small>
<details><summary>Model and evaluation</summary><p>The evaluation model averaged £1,060 absolute error on 19,527 held-out listings. The deployed model was then fitted on all 97,711 rows.</p>
<small>The sample covers nine brands and model years through 2020. All prices are in GBP.</small></details></aside></div>
<footer>Mazen Bassem · 9021 &nbsp; | &nbsp; Adham Ahmed · 8640 &nbsp; | &nbsp; Hazem Hassan · 8619 &nbsp; | &nbsp; Eyad Ahmed · 9073</footer></main>
<script>
let catalog, downloadURL;
function options(id,items,selected){const element=document.getElementById(id);element.replaceChildren(...items.map(x=>new Option(x,x,false,x===selected)));}
fetch('/catalog').then(r=>r.json()).then(data=>{
catalog=data; options('brand',Object.keys(data.brands),'Ford');
options('model',data.brands.Ford,'Fiesta');
options('transmission',data.transmission,'Manual');options('fuel_type',data.fuel_type,'Petrol');
}).catch(()=>document.getElementById('error').textContent='Could not load vehicle choices. Refresh the page.');
document.getElementById('brand').onchange=e=>options('model',catalog.brands[e.target.value]);
document.getElementById('form').onsubmit=async e=>{
e.preventDefault();const button=document.getElementById('submit');button.disabled=true;
document.getElementById('error').textContent='';document.getElementById('download').hidden=true;
try{
 const car=Object.fromEntries(new FormData(e.target));
 for(const key of ['year','mileage','engine_size','tax','mpg'])car[key]=car[key]===''?null:Number(car[key]);
 const response=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(car)});
 const result=await response.json();if(!response.ok)throw Error(result.error);
 document.getElementById('amount').textContent=new Intl.NumberFormat('en-GB',{style:'currency',currency:'GBP',maximumFractionDigits:0}).format(result.estimated_price_GBP);
 document.getElementById('description').textContent=car.year+' '+car.brand+' '+car.model+' · '+car.mileage.toLocaleString()+' miles';
 if(downloadURL)URL.revokeObjectURL(downloadURL);
 downloadURL=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));
 const link=document.getElementById('download');link.href=downloadURL;link.hidden=false;
}catch(error){document.getElementById('amount').textContent='—';document.getElementById('description').textContent='Please check your inputs.';document.getElementById('error').textContent=error.message;}
finally{button.disabled=false;}
};
</script></html>"""

def predict(car):
    if car.get("brand") not in catalog["brands"] or car.get("model") not in catalog["brands"][car["brand"]]:
        raise ValueError("Select a supported brand and model.")
    for key in ["transmission", "fuel_type"]:
        if car.get(key) not in catalog[key]:
            raise ValueError(f"Select a supported {key}.")
    for key in NUM:
        value = car.get(key)
        if key == "engine_size" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Enter a valid number for {key}.")
        if value < 0:
            raise ValueError(f"{key} must be zero or more.")
    if not 1970 <= car["year"] <= 2020 or int(car["year"]) != car["year"]:
        raise ValueError("Enter a model year between 1970 and 2020.")
    if car["mpg"] <= 0 or (car["engine_size"] is not None and not 0 < car["engine_size"] <= 10):
        raise ValueError("Fuel economy and engine size must be positive.")
    frame = pd.DataFrame([car])[CAT + NUM]
    frame[NUM] = frame[NUM].astype(float)
    value = float(model.predict(frame)[0])
    return {"vehicle": car, "estimated_price_GBP": round(value, 2)}

class Handler(BaseHTTPRequestHandler):
    def send(self, body, status=200, content_type="application/json"):
        raw = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/":
            self.send(PAGE, content_type="text/html")
        elif self.path == "/catalog":
            self.send(json.dumps(catalog))
        else:
            self.send('{"error":"Page not found"}', 404)

    def do_POST(self):
        if self.path != "/predict":
            self.send('{"error":"Page not found"}', 404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 10000:
                raise ValueError("Invalid request size.")
            car = json.loads(self.rfile.read(length))
            if not isinstance(car, dict):
                raise ValueError("Enter vehicle details.")
            result = predict(car)
            self.send(json.dumps(result))
        except (ValueError, KeyError, TypeError) as error:
            self.send(json.dumps({"error": str(error)}), 400)
        except Exception:
            self.send('{"error":"Prediction failed. Check the server terminal."}', 500)
            raise

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8501"))
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Car Price App — http://127.0.0.1:{port} — press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
