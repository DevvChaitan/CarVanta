# CarVanta

### Used-car price prediction for India

Can we estimate a fair price for a used car from its age, mileage, specifications, and location? CarVanta explores that question with machine learning and a simple web app.

The project compares powerful gradient-boosting models, tunes them with Optuna, and tests whether combining their predictions improves accuracy. The final model will power an interactive Streamlit app.

> **Project status:** In progress. The repository and data are set up; model development and the prediction app are next.

## Project snapshot

| | Details |
|---|---|
| Prediction target | Used-car price (`Price`) |
| Training data | 53,515 labeled cars |
| Test data | 5,615 cars without prices |
| Candidate models | CatBoost, LightGBM, XGBoost |
| Tuning | Optuna Bayesian/TPE search |
| App | Streamlit |

## Modeling approach

We will build a reliable validation baseline, tune each model using the same cross-validation folds, and compare results with RMSE, MAE, and R-squared. Blending or stacking will be kept only if it improves validation performance over the strongest individual model. The unlabeled test set is reserved for generating predictions, not measuring accuracy.

## Planned app

- Estimate a price from car details such as maker, model, year, mileage, and location.
- Upload a CSV to get predictions for multiple cars.
- Explore how car age and distance driven relate to price.
- Show an indicative price range alongside the estimate.

## Data

The supplied files are in [`Datasets/`](./Datasets/):

- `Cap_Training_Data_2025.csv` — vehicle details and the target price.
- `Cap_Test_Data_2025.csv` — vehicle details for final predictions.
- `Cap_Sample_Submission_2025.csv` — required `ID,Price` output format.

The original project brief is in [`docs/Project_Brief.pdf`](./docs/Project_Brief.pdf).

## Run locally

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The current Streamlit entry point is a scaffold. Prediction features will be added after the training pipeline is built.

## Repository layout

```text
Datasets/       Supplied CSV files
docs/           Project brief
notebooks/      Analysis and experiments
src/carvanta/   Reusable training and prediction code
models/         Local model artifacts (not committed)
outputs/        Local predictions and reports (not committed)
app.py          Streamlit entry point
```

Contributions and suggestions are welcome as the project develops.
