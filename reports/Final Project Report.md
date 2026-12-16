# Used-Car Price Prediction: Final Project and Deployment Report

## Executive summary

This project explored vehicle-price patterns across three separately processed datasets and developed a UK used-car price estimator. The final deployed predictor is a CatBoost regression model trained on 97,711 historical UK listings. On the project's held-out evaluation split, the selected CatBoost model achieved a mean absolute error (MAE) of GBP 1,060.20, compared with GBP 1,138.48 for the Random Forest baseline.

The Streamlit interface accepts vehicle specifications and returns a historical GBP listing-price estimate. The Docker image packages that interface with its model, cleaned data, dependencies, and theme configuration. These results are historical project evaluation results; they do not establish the accuracy of predictions on today's market or on the final model after it was refitted on all available rows.

## Project scope and data

The repository contains three datasets, processed and analyzed separately because they represent different markets and schemas:

| Dataset | Cleaned size | Use in the project |
|---|---:|---|
| Data 1: UK used-car listings | 97,711 rows, nine brands | Main market analysis and final price-prediction model |
| Data 2: used-car price prediction listings | 4,009 rows | Separate preprocessing exercise; prices are in USD |
| Data 3: Car Price Assignment | 201 rows | Separate exploratory data analysis; not used to train the UK model |

For Data 1, nine manufacturer files were combined after standardizing fields and brand names. Preprocessing removed 1,475 exact duplicates and one record with an invalid model year. The cleaned Data 1 file has no duplicate rows. The model's input features are brand, model, year, mileage, transmission, fuel type, engine size, annual road tax, and fuel economy.

The UK sample covers nine brands and model years through 2020. The final model uses the cleaned Data 1 dataset; the other two datasets are not merged into its training data.

## Model development and evaluation

The final CatBoost experiment selected a 5,976-tree model. The evaluation split contains 19,527 listings; the recorded partition sizes are 62,528 training rows, 15,656 validation rows, and 19,527 test rows. Identical vehicle profiles were assigned to the same partition.

| Test metric | Random Forest baseline | Selected CatBoost |
|---|---:|---:|
| MAE | GBP 1,138.48 | GBP 1,060.20 |
| RMSE | GBP 1,897.52 | GBP 1,751.31 |
| R-squared | 0.9633 | 0.96875 |

MAE summarizes the average absolute difference between predicted and observed listing prices. RMSE gives larger errors more weight. R-squared describes the proportion of target variation explained on this evaluation split. CatBoost performed better than the reported Random Forest baseline on all three metrics.

The app's rounded model-performance note reports an MAE of about GBP 1,060 on 19,527 held-out listings. The more precise values above come from the saved test metrics.

## Redesigned Streamlit interface

The Streamlit UI organizes inputs into three panels:

1. **Your car:** brand, model, and model year.
2. **Mileage and fuel:** mileage, transmission, and fuel type.
3. **Engine and running costs:** engine size, road tax, and fuel economy.

The app displays a GBP listing-price estimate, the corresponding vehicle summary, and a downloadable JSON file containing the submitted vehicle details and estimate. For context, it also shows the estimate against historical prices for the selected brand and compares it with that brand's historical median.

The context band uses the 5th and 95th percentiles of observed prices for that brand in the cleaned dataset. It is descriptive context only: it is not a prediction interval, uncertainty estimate, valuation guarantee, or substitute for inspecting a vehicle.

## Deployment

### Docker

The Docker image uses Python 3.12 slim, installs the deployment dependencies, and copies in the Streamlit app, theme configuration, cleaned Data 1 file, and final CatBoost model. From the repository root:

```sh
docker build -t used-car-price-app .
docker run --rm -p 8501:8501 used-car-price-app
```

Open `http://localhost:8501`. The container listens on port 8501. Docker provides a repeatable way to run the app without installing the notebook and training dependencies on the host.

### Streamlit Community Cloud

The repository can also be deployed on Streamlit Community Cloud with `streamlit_app.py` as the main file and `requirements.txt` as its dependency file. The model and cleaned dataset are committed with the app, so the deployment does not require separate database credentials or application secrets.

## Limitations and interpretation

- **Historical market:** listing dates are not a model input, and the data ends at model year 2020. Prices may not reflect current market conditions.
- **Vehicle condition and specification:** the model does not receive vehicle condition, accident history, location, trim, optional equipment, or service history. Differences in these attributes can materially affect real prices.
- **Evaluation reuse:** the test set was reused in earlier project experiments. Treat the metrics as historical project comparisons, not as a fresh independent benchmark.
- **Final model has no independent test score:** after evaluation, the deployment model was fitted on all 97,711 rows, including the test rows. Its performance on genuinely unseen, recent listings has not been measured by the saved split.
- **Listing prices are not sale prices:** the target data consists of advertised listing prices. An estimate is not a sale-price guarantee or professional valuation.
- **Brand range is not model uncertainty:** the UI's price distribution describes historical prices for a brand, not uncertainty around an individual prediction.

Use the estimate as an informational starting point only. For stronger evidence of current-market performance, retrain on recent data and evaluate once on a newly collected, untouched test set.

## Reproducibility and related material

- Final evaluation metrics: `outputs/final-catboost/test_metrics.json`
- Expanded CatBoost results and diagnostics: [Final CatBoost Model Report Expanded](Final%20CatBoost%20Model%20Report%20Expanded.pdf)
- Data preprocessing details: [Step 1 report](step-01-preprocessing.md)
- Exploratory analysis details: [Step 2 report](step-02-eda.md)
- App entry point: `streamlit_app.py`
- Docker definition: `../Dockerfile`
