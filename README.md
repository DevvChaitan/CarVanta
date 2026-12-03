# CarVanta

Used-car price prediction for the Indian market. The project will train and compare CatBoost, LightGBM, and XGBoost models, tune them with Optuna, and serve price estimates through Streamlit.

## Project roadmap

1. **Set up and inspect the data** — verify schemas, missing values, duplicates, target distribution, unusual values, and train/test alignment. Check whether `manufacture_year` and `Age of car` conflict. Keep `ID` for outputs, not as a predictive feature.
2. **Build a validation plan and baseline** — reserve a reproducible holdout set and use cross-validation on training data. Establish simple baselines and report RMSE, MAE, and R² on the original price scale.
3. **Prepare model inputs** — handle missing and inconsistent values without leaking validation information. Keep categorical variables native for CatBoost; create compatible preprocessing for LightGBM and XGBoost. Compare sensible target transformations only through validation.
4. **Tune strong individual models** — use Optuna's Bayesian/TPE sampler with pruning and reproducible cross-validation to tune CatBoost, LightGBM, and XGBoost. Track search spaces, scores, runtime, and best parameters. Use early stopping where supported.
5. **Compare and combine models** — evaluate tuned candidates on the same folds. Try simple weighted blending and out-of-fold stacking, with the meta-model trained only on out-of-fold predictions. Keep a fusion only if it improves validation results over the best single model.
6. **Finalize the predictor** — select using validation evidence, retrain the complete pipeline on all labeled data, save the model and metadata, then predict the unlabeled test data. Write a CSV matching the sample's `ID,Price` format.
7. **Build the Streamlit app** — add a single-car form, cached model loading, clear price estimates, and a clearly labeled indicative ±5% range. Add CSV batch prediction and charts for age and distance trends.
8. **Verify and deploy** — check input validation, missing fields, single and batch predictions, output schema, and consistency with the saved pipeline. Record final holdout metrics, then deploy to Streamlit Community Cloud (or another chosen host) with setup instructions and no secrets in the repository.

## Repository layout

```text
CarVanta/
├── Datasets/                 # Supplied training, test, and submission CSV files
├── docs/                     # Project brief and project documentation
├── notebooks/                # EDA, experiments, tuning, and model evaluation
├── src/carvanta/             # Reusable data, training, and prediction code
├── models/                   # Locally generated model artifacts (ignored by Git)
├── outputs/                  # Locally generated predictions and reports (ignored by Git)
├── app.py                    # Streamlit application entry point
├── requirements.txt
└── .gitignore
```

## Data files

- `Datasets/Cap_Training_Data_2025.csv` includes the `Price` target.
- `Datasets/Cap_Test_Data_2025.csv` has no target; use it for final predictions, not metric calculation.
- `Datasets/Cap_Sample_Submission_2025.csv` defines the expected `ID,Price` output format.

## Start locally

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The training pipeline and app will be filled in as we work through the roadmap.
