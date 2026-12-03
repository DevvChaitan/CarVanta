# CarVanta

### Indian used-car price prediction

CarVanta estimates the market price of a pre-owned car from its make, model, age, distance driven, specifications, ownership, and location. It combines a reproducible machine-learning training pipeline with a Streamlit interface for individual estimates and batch predictions.

**Status:** The first tuned model and local app are ready. A public app deployment is still pending.

## How it works

1. **Prepare the data.** The training file has 53,515 labeled cars. The test file has 5,615 cars without prices, and the sample submission defines the required `ID,Price` output. The pipeline standardizes blank values, checks the input schema, keeps `ID` out of model features, and handles missing numeric and categorical values.
2. **Tune candidate models.** CatBoost, LightGBM, and XGBoost are tuned with Optuna's TPE sampler (Bayesian search). The search compares raw-price and log-price targets, uses early stopping, and evaluates candidates with reproducible 3-fold cross-validation. The initial search used 8,000 stratified rows and 12 trials per model.
3. **Compare validation results.** A separate stratified holdout of 10,703 cars is used to compare RMSE, MAE, and R-squared. Test rows have no known prices, so they are reserved for final predictions rather than evaluation.
4. **Select and refit.** XGBoost was selected. A non-negative weighted blend was also evaluated, but its out-of-fold gain was below the 0.5% selection threshold and its holdout score was slightly worse. The selected XGBoost pipeline is then refit on all 53,515 labeled rows.
5. **Predict and serve.** The fitted pipeline produces the test submission and powers the Streamlit app. The app supports a single-car estimate, CSV batch predictions, and charts of median prices by age and distance driven.

## Holdout results

| Model | RMSE (INR) | MAE (INR) | R-squared |
|---|---:|---:|---:|
| **XGBoost (selected)** | **189,939** | **109,771** | **0.9492** |
| Weighted ensemble | 191,045 | 112,127 | 0.9486 |
| CatBoost | 194,011 | 112,998 | 0.9470 |
| LightGBM | 208,577 | 123,946 | 0.9387 |
| Median baseline | 869,171 | 599,192 | -0.0643 |

The validation comparison is saved to `outputs/model_comparison.csv` after training. The test prediction file contains 5,615 rows with the sample's `ID,Price` columns.

## Streamlit app

The app lets a user enter car details and receive an estimated price with an indicative +/- 5% range. The range is a simple guide, not a statistical confidence interval. Users can also upload a CSV with the supplied feature columns to download batch predictions.

**Live demo:** Not deployed yet. [Open the Streamlit app source](./app.py); follow the local setup below to run it. A public app URL will be added after deployment.

## Data and project files

- [`Datasets/`](./Datasets/) contains the supplied training, test, and sample submission files.
- [`docs/Project_Brief.pdf`](./docs/Project_Brief.pdf) contains the project requirements.
- [`notebooks/01_data_exploration.ipynb`](./notebooks/01_data_exploration.ipynb) contains the executed data exploration, charts, and saved evaluation results.
- [`src/carvanta/`](./src/carvanta/) contains the reusable data, training, and prediction code.

Generated model files and predictions are ignored by Git. A fresh checkout needs a training run before the app can make predictions.

## Run locally

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Train and evaluate the pipeline from the repository root:

```bash
python -m carvanta.train --trials 12 --folds 3 --tuning-rows 8000
```

Optuna studies are saved under `outputs/optuna/` and resume up to the requested total trial count. Increase `--trials` (for example, to 20) for a longer search. The model is saved under `models/`, metrics and comparison results under `outputs/`, and test predictions to `outputs/test_predictions.csv`.

Launch the app after training:

```bash
streamlit run app.py
```

## Repository layout

```text
Datasets/       Supplied CSV files
docs/           Project brief
notebooks/      Data exploration and results
src/carvanta/   Data preparation, tuning, evaluation, and prediction
models/         Local fitted model artifacts (not committed)
outputs/        Local metrics and predictions (not committed)
app.py          Streamlit interface
```
