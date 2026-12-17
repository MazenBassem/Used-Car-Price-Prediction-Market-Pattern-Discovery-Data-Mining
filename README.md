# Used Car Price Prediction

Train and compare regression models, inspect pricing patterns, and run a local car-price app. The final predictor is CatBoost, trained on 97,711 historical UK used-car listings.

| Team member | Student ID |
| --- | --- |
| Mazen Bassem | 9021 |
| Adham Ahmed | 8640 |
| Hazem Hassan | 8619 |
| Eyad Ahmed | 9073 |

## 1. Download the project

Install Git and Python 3.12, then clone the repository.

~~~sh
git clone https://github.com/MazenBassem/Used-Car-Price-Prediction-Market-Pattern-Discovery-Data-Mining.git
cd Used-Car-Price-Prediction-Market-Pattern-Discovery-Data-Mining
~~~

If you already cloned it, open its folder in Terminal and update it.

~~~sh
git pull --ff-only
~~~

The cleaned datasets and final model are included. The repository download includes a model file of approximately 57 MB.

## 2. Set up Python

Run commands from the repository root, the folder containing this README.

### macOS and Linux

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebooks.txt
~~~

### Windows PowerShell

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-notebooks.txt
~~~

Activate the environment again whenever you open a new terminal. `requirements-notebooks.txt` includes the libraries for all model notebooks, including PyTorch. `requirements.txt` contains the smaller Streamlit deployment dependencies.

## 3. Run the prediction app

The redesigned Streamlit app is the primary interface used by Docker and Streamlit Community Cloud. To run it directly, install the deployment dependencies from `requirements.txt` in a compatible Python environment, then start Streamlit:

~~~sh
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
~~~

Open [http://localhost:8501](http://localhost:8501). The interface groups inputs into car, mileage/fuel, and engine/running-cost panels. It updates the estimated GBP listing price as inputs change, shows the estimate against the selected brand's historical price distribution, and can download the estimate and vehicle inputs as JSON. The brand range and median are descriptive dataset context, not a confidence interval.

The deployment and notebook requirement files have different pandas constraints; use the matching dependency set for the app or notebooks rather than combining both files in one environment. Docker is the self-contained option for running the redesigned app.

The lightweight local-only interface is also available:

~~~sh
python local_app/app.py
~~~

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser. Keep this terminal open during use. Press Ctrl+C to stop the app.

On macOS, you can also double-click **Open Car Price App.command** after setup. This launcher starts the app in the background, opens the browser and writes server messages to local_app/server.log. Reopening the launcher reuses an already running app.

1. Select the brand and model.
2. Enter the year, mileage, gearbox, fuel type, engine size, annual road tax and fuel economy.
3. Click **Estimate price**.
4. Optionally select **Download estimate** to save the vehicle details and price as JSON.

| Input | Unit |
| --- | --- |
| Mileage | Miles |
| Engine size | Litres; leave blank if unknown |
| Road tax | Annual GBP |
| Fuel economy | UK miles per gallon |
| Output | GBP listing-price estimate |

The included deployment model is models/final_catboost.cbm. The sample covers nine brands and model years through 2020. Current market dates and detailed vehicle condition are absent from its inputs.

## Deploy on Streamlit Community Cloud

Push this repository to GitHub, open [Streamlit Community Cloud](https://share.streamlit.io/), and create a new app from the repository.

Use these deployment settings:

| Setting | Value |
| --- | --- |
| Repository | `MazenBassem/Used-Car-Price-Prediction-Market-Pattern-Discovery-Data-Mining` |
| Branch | `main` |
| Main file path | `streamlit_app.py` |
| Python dependencies | `requirements.txt` |

The repository includes the cleaned UK dataset and final CatBoost model, so no additional secrets or database configuration are required.

## Run the Streamlit app with Docker

Install Docker Desktop (or Docker Engine), then run these commands from the repository root:

~~~sh
docker build -t used-car-price-app .
docker run --rm -p 8501:8501 used-car-price-app
~~~

Open [http://localhost:8501](http://localhost:8501). Press Ctrl+C in the terminal to stop the container. The image includes the redesigned Streamlit app, its deployment dependencies, the `.streamlit/config.toml` theme, the final model and the cleaned dataset; notebooks and training files are excluded.

## 4. Open and run the notebooks in VS Code

Install the **Python** and **Jupyter** extensions in VS Code. Open the repository folder, then open the desired notebook.

1. Click **Select Kernel** in the notebook.
2. Choose **Python Environments** and select this project's .venv.
3. Click **Run All** to execute the notebook from the top.
4. Watch the outputs below each cell. Save the notebook after it finishes to retain charts and results.

Run each notebook once at a time. The terminal execution method below is another way to execute a notebook.

| Notebook | Purpose |
| --- | --- |
| [car-price-eda.ipynb](notebooks/car-price-eda.ipynb) | Explore the separate 201-row Car Price Assignment dataset. |
| [uk-price-baseline.ipynb](notebooks/uk-price-baseline.ipynb) | Compare Linear Regression, Decision Tree and Random Forest on UK data. |
| [uk-price-ft-transformer.ipynb](notebooks/uk-price-ft-transformer.ipynb) | Train the transformer and plot training curves. |
| [uk-price-catboost.ipynb](notebooks/uk-price-catboost.ipynb) | Compare CatBoost models fitted to price and log price. |
| [uk-price-catboost-final.ipynb](notebooks/uk-price-catboost-final.ipynb) | Run the intensive final CatBoost experiment. |

Each modeling notebook can run independently. The final CatBoost notebook generates the saved split CSVs automatically. Its stages are:

1. Check data and split isolation.
2. Search 32 configurations with up to 6,000 trees each.
3. Compare the best three using three grouped folds.
4. Refit the selection on training plus validation and evaluate the test split.
5. Save an evaluation model and per-listing predictions.
6. Fit the deployment model on all available rows and save it.
7. Predict the example car.

The historical completed run took approximately one hour on the project's M5 MacBook Pro. Actual runtime depends on settings, other activity and hardware.

### JupyterLab alternative

~~~sh
python -m jupyterlab
~~~

Open a notebook through JupyterLab and choose **Run > Run All Cells**.

## 5. Run final training from Terminal

From the repository root, with .venv activated:

~~~sh
python -u -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=-1 notebooks/uk-price-catboost-final.ipynb
~~~

This command saves the executed notebook in place. Allow all cells to finish. A successful run logs **COMPLETE** after saving the deployment model.

Every run gets a timestamped folder under outputs/uk-modeling/final_catboost_runs/. The notebook prints that folder path. Progress, including every 100 boosting iterations, is saved in its training.log.

On macOS/Linux, use a second terminal to follow the newest run:

~~~sh
tail -f "$(ls -td outputs/uk-modeling/final_catboost_runs/* | head -1)/training.log"
~~~

In Windows PowerShell:

~~~powershell
$run = Get-ChildItem outputs/uk-modeling/final_catboost_runs -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content (Join-Path $run.FullName "training.log") -Wait
~~~

During model selection, CatBoost labels validation metrics as "test" in its progress lines. The final test split is evaluated after the configuration is selected.

### What training saves

| File in the run folder | Contents |
| --- | --- |
| training.log | Search, fold, evaluation and final-fit progress |
| search_config.json / search_results.csv | Candidate settings and validation results |
| cross_validation.csv / selection.json | Fold scores and selected configuration |
| test_metrics.json / test_predictions.csv | Evaluation results and individual predictions |
| test_error_by_brand.csv | Brand-level errors |
| evaluation.png / feature_importance.png | Diagnostic charts |
| environment.json / data_fingerprints.json | Package versions and source-data hashes |
| evaluation_model.cbm | Model fitted on training plus validation |
| final_catboost.cbm / final_catboost.joblib | Deployment model fitted on all rows |

New training runs save models in their own folders. The app loads models/final_catboost.cbm. To use a newly trained model, stop the app, copy the new run's final_catboost.cbm to that path, and restart the app.

## 6. Review the completed results

| Test metric | Random Forest | Selected CatBoost |
| --- | ---: | ---: |
| MAE | £1,138.48 | £1,060.20 |
| RMSE | £1,897.52 | £1,751.31 |
| R² | 0.9633 | 0.96875 |

The evaluated CatBoost model used 5,976 trees. Its evaluation set contained 19,527 listings. Training, validation and testing contain 62,528, 15,656 and 19,527 rows respectively. Identical vehicle profiles stay in one partition.

The test set was reused in earlier project experiments. These scores describe historical comparisons. The deployment model was subsequently fitted on all 97,711 rows, including those test listings, and has no independent test score.

- [Saved final experiment outputs](outputs/final-catboost/)
- [Final project and deployment report](reports/Final%20Project%20Report.pdf) ([editable Markdown source](reports/Final%20Project%20Report.md))
- [Expanded report with training and error diagnostics](reports/Final%20CatBoost%20Model%20Report%20Expanded.pdf)
- [Report with online comparisons and website screenshot](reports/Final%20CatBoost%20Report%20with%20Online%20Comparisons.pdf)
- [Preprocessing report](reports/step-01-preprocessing.md)
- [EDA report](reports/step-02-eda.md)

Online comparison examples were selected for small price differences and use asking prices, including archived adverts. Tax and MPG were estimated from matching specification medians. The results folder also retains earlier Fiesta sale comparisons with larger errors.

## 7. Data and preprocessing

| Dataset | Raw input location | Included cleaned file |
| --- | --- | --- |
| [Data 1 — UK used cars](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) | data/raw/data1/ | data/processed/data1_cleaned.csv |
| [Data 2 — Used Car Price Prediction](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) | data/raw/data2/used_cars.csv | data/processed/data2_cleaned.csv |
| Data 3 — Car Price Assignment | data/raw_data/CarPrice_Assignment.csv, included | data/processed/data3_cleaned.csv |

Each dataset is processed separately because the markets and schemas differ. The cleaned CSVs are ready to use. To rebuild them, place the original files in the indicated folders and run the relevant script:

~~~sh
python src/preprocess_data1.py
python src/preprocess_data2.py
python src/preprocess_data3.py
~~~

The Data 3 EDA examines a separate sample from the UK price-prediction experiments.

## 8. Run the checks

~~~sh
python -m unittest discover -s tests -v
~~~

The tests cover preprocessing, deterministic group splits, complete row coverage and prediction with missing numeric values or unseen categories.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Local website does not open | Run python local_app/app.py from the repository root, then open http://127.0.0.1:8501. |
| ModuleNotFoundError | Activate .venv, install requirements.txt and select the same environment as the notebook kernel. |
| Python 3.12 command unavailable | Install Python 3.12, then repeat setup. On Windows use py -3.12. |
| Model file missing | Update the repository with git pull --ff-only and check models/final_catboost.cbm. |
| Dataset or src import missing | Open the repository folder in VS Code and start Jupyter from the repository root. |
| `Address already in use` while `local_app/app.py` runs under Streamlit | `local_app/app.py` is a standalone HTTP server, not a Streamlit app. Start it with `python local_app/app.py`. To run the Streamlit interface, use `streamlit run streamlit_app.py` instead. Both use port 8501 by default; set `PORT` to a free port to run them together. |
| Port 8501 already in use when starting the local app with Python | Open the existing app at http://127.0.0.1:8501, or start the local app on another port: `PORT=8502 python local_app/app.py` (PowerShell: `$env:PORT="8502"; python local_app/app.py`). |
| macOS launcher closes unexpectedly | Run ./Open\ Car\ Price\ App.command from an open terminal and read the message or local_app/server.log. |
| Notebook shows little terminal output | Read the current run's training.log, or run the notebook in VS Code to see cell output directly. |
| Training was interrupted | Completed trial files and logs remain in that run folder. Run All begins a fresh run. |
