"""Optuna tuning, validation, ensembling, and final model export."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from .data import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    SAMPLE_SUBMISSION_PATH,
    TARGET_COLUMN,
    TEST_PATH,
    TRAIN_PATH,
    feature_frame,
    feature_metadata,
    load_test_data,
    load_training_data,
    normalize_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "carvanta_model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OPTUNA_DIR = OUTPUT_DIR / "optuna"
MODEL_NAMES = ("catboost", "lightgbm", "xgboost")
STUDY_VERSION = "v2"


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "rmse": rmse(actual, predicted),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def make_strata(target: pd.Series, folds: int = 10) -> np.ndarray:
    """Create target quantile groups for representative holdout and CV folds."""
    bins = max(2, min(folds, len(target) // 100))
    return pd.qcut(target, q=bins, labels=False, duplicates="drop").to_numpy()


def split_training_data(
    features: pd.DataFrame, target: pd.Series, seed: int, folds: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=seed,
        stratify=make_strata(target, folds=10),
    )


def make_cv_splits(target: pd.Series, folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    strata = make_strata(target, folds=10)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(target)), strata))


def make_preprocessor() -> ColumnTransformer:
    numeric_columns = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS]
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, list(CATEGORICAL_COLUMNS)),
            ("numeric", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def suggest_parameters(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Define bounded, compute-aware Bayesian search spaces for each model."""
    params: dict[str, Any] = {
        "target_transform": trial.suggest_categorical("target_transform", ["none", "log1p"])
    }
    if model_name == "catboost":
        params.update(
            iterations=trial.suggest_int("iterations", 200, 500, step=100),
            depth=trial.suggest_int("depth", 4, 7),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True),
            random_strength=trial.suggest_float("random_strength", 0.0, 2.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 3.0),
            border_count=trial.suggest_categorical("border_count", [32, 64]),
        )
    elif model_name == "lightgbm":
        params.update(
            n_estimators=trial.suggest_int("n_estimators", 250, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 80),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.65, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 20.0, log=True),
        )
    elif model_name == "xgboost":
        params.update(
            n_estimators=trial.suggest_int("n_estimators", 250, 800, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 12.0, log=True),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.65, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
            gamma=trial.suggest_float("gamma", 0.0, 5.0),
        )
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    return params


def fit_candidate(
    model_name: str,
    params: dict[str, Any],
    features: pd.DataFrame,
    target: pd.Series | np.ndarray,
    seed: int,
    jobs: int,
    eval_features: pd.DataFrame | None = None,
    eval_target: pd.Series | np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit one native CatBoost model or one encoded sklearn pipeline."""
    model_params = dict(params)
    target_transform = model_params.pop("target_transform", "none")
    y = np.asarray(target, dtype=float)
    y_eval = None if eval_target is None else np.asarray(eval_target, dtype=float)
    if target_transform == "log1p":
        y = np.log1p(y)
        if y_eval is not None:
            y_eval = np.log1p(y_eval)

    if model_name == "catboost":
        estimator = CatBoostRegressor(
            **model_params,
            loss_function="RMSE",
            eval_metric="RMSE",
            boosting_type="Plain",
            one_hot_max_size=10,
            random_seed=seed,
            thread_count=jobs,
            verbose=False,
            allow_writing_files=False,
        )
        fit_kwargs: dict[str, Any] = {"cat_features": list(CATEGORICAL_COLUMNS)}
        if eval_features is not None and y_eval is not None:
            fit_kwargs.update(eval_set=(eval_features, y_eval), early_stopping_rounds=40)
        estimator.fit(features, y, **fit_kwargs)
    else:
        preprocessor = make_preprocessor()
        x_fit = preprocessor.fit_transform(features)
        x_eval = preprocessor.transform(eval_features) if eval_features is not None else None
        if model_name == "lightgbm":
            regressor = LGBMRegressor(
                **model_params,
                objective="regression",
                random_state=seed,
                n_jobs=jobs,
                verbosity=-1,
                subsample_freq=1,
            )
        elif model_name == "xgboost":
            xgb_kwargs: dict[str, Any] = {}
            if eval_features is not None and y_eval is not None:
                xgb_kwargs["early_stopping_rounds"] = 60
            regressor = XGBRegressor(
                **model_params,
                objective="reg:squarederror",
                eval_metric="rmse",
                tree_method="hist",
                random_state=seed,
                n_jobs=jobs,
                verbosity=0,
                **xgb_kwargs,
            )
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
        if model_name == "lightgbm" and eval_features is not None and y_eval is not None:
            evaluation_args: dict[str, Any]
            if "eval_X" in inspect.signature(regressor.fit).parameters:
                evaluation_args = {"eval_X": x_eval, "eval_y": y_eval}
            else:
                evaluation_args = {"eval_set": [(x_eval, y_eval)]}
            regressor.fit(
                x_fit,
                y,
                **evaluation_args,
                callbacks=[early_stopping(60, verbose=False), log_evaluation(0)],
            )
        elif model_name == "xgboost" and eval_features is not None and y_eval is not None:
            regressor.fit(x_fit, y, eval_set=[(x_eval, y_eval)], verbose=False)
        else:
            regressor.fit(x_fit, y)
        estimator = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])

    best_iteration: int | None = None
    if eval_features is not None:
        if model_name == "catboost":
            iteration = estimator.get_best_iteration()
            best_iteration = int(iteration + 1) if iteration is not None and iteration >= 0 else None
        elif model_name == "lightgbm":
            iteration = getattr(estimator.named_steps["regressor"], "best_iteration_", None)
            best_iteration = int(iteration) if iteration else None
        else:
            iteration = getattr(estimator.named_steps["regressor"], "best_iteration", None)
            best_iteration = int(iteration + 1) if iteration is not None else None

    return {
        "name": model_name,
        "estimator": estimator,
        "target_transform": target_transform,
        "best_iteration": best_iteration,
    }


def predict_candidate(candidate: dict[str, Any], features: pd.DataFrame) -> np.ndarray:
    prediction = np.asarray(candidate["estimator"].predict(features), dtype=float)
    if candidate.get("target_transform") == "log1p":
        prediction = np.expm1(prediction)
    return np.clip(prediction, a_min=0.0, a_max=None)


def tune_model(
    model_name: str,
    features: pd.DataFrame,
    target: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    trials: int,
    seed: int,
    jobs: int,
) -> optuna.Study:
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    study_tag = f"{STUDY_VERSION}_{len(features)}rows_{len(splits)}folds"
    database = (OPTUNA_DIR / f"{model_name}_{study_tag}.sqlite3").resolve()
    storage_url = f"sqlite:///{database.as_posix()}"
    study_name = f"carvanta_{model_name}_{study_tag}"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=seed, multivariate=True, n_startup_trials=5
        ),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_parameters(trial, model_name)
        fold_scores: list[float] = []
        best_iterations: list[int] = []
        for fold_number, (fit_indices, valid_indices) in enumerate(splits, start=1):
            candidate = fit_candidate(
                model_name,
                params,
                features.iloc[fit_indices],
                target.iloc[fit_indices],
                seed=seed + fold_number,
                jobs=jobs,
                eval_features=features.iloc[valid_indices],
                eval_target=target.iloc[valid_indices],
            )
            predictions = predict_candidate(candidate, features.iloc[valid_indices])
            score = rmse(target.iloc[valid_indices].to_numpy(), predictions)
            fold_scores.append(score)
            if candidate.get("best_iteration"):
                best_iterations.append(candidate["best_iteration"])
            trial.report(float(np.mean(fold_scores)), step=fold_number - 1)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if best_iterations:
            trial.set_user_attr("best_iterations", best_iterations)
        return float(np.mean(fold_scores))

    running_trials = study.get_trials(states=(optuna.trial.TrialState.RUNNING,))
    for stale_trial in running_trials:
        study.tell(stale_trial.number, state=optuna.trial.TrialState.FAIL)
    completed = len(
        study.get_trials(
            states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        )
    )
    additional_trials = max(0, trials - completed)
    if additional_trials:
        study.optimize(
            objective,
            n_trials=additional_trials,
            n_jobs=1,
            show_progress_bar=True,
            gc_after_trial=True,
            callbacks=[
                lambda current_study, trial: print(
                    f"{model_name} trial #{trial.number + 1}: "
                    f"{trial.state.name}"
                    + (f" - CV RMSE {trial.value:,.2f}" if trial.value is not None else ""),
                    flush=True,
                )
            ],
        )
    complete_trials = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if not complete_trials:
        raise RuntimeError(f"No successful Optuna trials completed for {model_name}.")
    return study


def out_of_fold_predictions(
    model_name: str,
    params: dict[str, Any],
    features: pd.DataFrame,
    target: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    jobs: int,
) -> np.ndarray:
    predictions = np.full(len(features), np.nan, dtype=float)
    for fold_number, (fit_indices, valid_indices) in enumerate(splits, start=1):
        candidate = fit_candidate(
            model_name,
            params,
            features.iloc[fit_indices],
            target.iloc[fit_indices],
            seed=seed + 100 + fold_number,
            jobs=jobs,
            eval_features=features.iloc[valid_indices],
            eval_target=target.iloc[valid_indices],
        )
        predictions[valid_indices] = predict_candidate(candidate, features.iloc[valid_indices])
    if np.isnan(predictions).any():
        raise RuntimeError(f"Incomplete out-of-fold predictions for {model_name}.")
    return predictions


def optimize_blend_weights(
    prediction_matrix: np.ndarray, actual: np.ndarray
) -> tuple[np.ndarray, float]:
    """Find non-negative weights summing to one using OOF predictions only."""
    from scipy.optimize import minimize

    count = prediction_matrix.shape[0]
    initial = np.full(count, 1.0 / count)

    def objective(weights: np.ndarray) -> float:
        return float(np.mean((actual - weights @ prediction_matrix) ** 2))

    solution = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints=[{"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}],
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    weights = solution.x if solution.success else initial
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum()
    return weights, rmse(actual, weights @ prediction_matrix)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)


def run_training(
    train_path: str | Path = TRAIN_PATH,
    test_path: str | Path = TEST_PATH,
    sample_path: str | Path = SAMPLE_SUBMISSION_PATH,
    trials: int = 20,
    folds: int = 3,
    tuning_rows: int = 8000,
    seed: int = 42,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Tune candidates, report holdout metrics, fit the selected model, and export."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    jobs = jobs or max(1, min(8, (os.cpu_count() or 2) // 2))
    if trials < 1:
        raise ValueError("--trials must be at least 1.")
    if folds < 2:
        raise ValueError("--folds must be at least 2.")

    training = load_training_data(train_path)
    all_features = feature_frame(training)
    target = training[TARGET_COLUMN].reset_index(drop=True)
    all_features = all_features.reset_index(drop=True)
    x_train, x_holdout, y_train, y_holdout = split_training_data(
        all_features, target, seed, folds
    )
    x_train, x_holdout = x_train.reset_index(drop=True), x_holdout.reset_index(drop=True)
    y_train, y_holdout = y_train.reset_index(drop=True), y_holdout.reset_index(drop=True)
    tuning_rows = min(max(tuning_rows, folds * 100), len(x_train))
    if tuning_rows < len(x_train):
        x_tune, _, y_tune, _ = train_test_split(
            x_train,
            y_train,
            train_size=tuning_rows,
            random_state=seed + 1,
            stratify=make_strata(y_train),
        )
        x_tune, y_tune = x_tune.reset_index(drop=True), y_tune.reset_index(drop=True)
    else:
        x_tune, y_tune = x_train, y_train
    cv_splits = make_cv_splits(y_tune, folds, seed)

    print(
        f"Tuning rows: {len(x_tune):,} | Holdout rows: {len(x_holdout):,} "
        f"| Final fit rows: {len(all_features):,}"
    )
    print(f"Features: {len(FEATURE_COLUMNS)} | CV folds: {folds} | Optuna trials/model: {trials}")
    print(f"CPU workers/model: {jobs}\n")

    studies: dict[str, optuna.Study] = {}
    best_params: dict[str, dict[str, Any]] = {}
    cv_predictions: dict[str, np.ndarray] = {}
    fitted_for_holdout: dict[str, dict[str, Any]] = {}
    holdout_predictions: dict[str, np.ndarray] = {}

    for model_name in MODEL_NAMES:
        print(f"Tuning {model_name}...")
        study = tune_model(
            model_name,
            x_tune,
            y_tune,
            cv_splits,
            trials=trials,
            seed=seed,
            jobs=jobs,
        )
        studies[model_name] = study
        best_params[model_name] = dict(study.best_params)
        best_iterations = study.best_trial.user_attrs.get("best_iterations", [])
        if best_iterations:
            iteration_key = "iterations" if model_name == "catboost" else "n_estimators"
            best_params[model_name][iteration_key] = max(50, int(np.median(best_iterations)))
        print(f"Best CV RMSE: {study.best_value:,.2f}")

        cv_predictions[model_name] = out_of_fold_predictions(
            model_name,
            best_params[model_name],
            x_tune,
            y_tune,
            cv_splits,
            seed=seed,
            jobs=jobs,
        )
        fitted_for_holdout[model_name] = fit_candidate(
            model_name,
            best_params[model_name],
            x_train,
            y_train,
            seed=seed,
            jobs=jobs,
        )
        holdout_predictions[model_name] = predict_candidate(
            fitted_for_holdout[model_name], x_holdout
        )

    model_order = list(MODEL_NAMES)
    oof_matrix = np.vstack([cv_predictions[name] for name in model_order])
    optimized_weights, blend_cv_rmse = optimize_blend_weights(
        oof_matrix, y_tune.to_numpy()
    )
    single_cv_rmse = {
        name: rmse(y_tune.to_numpy(), cv_predictions[name]) for name in model_order
    }
    best_single = min(single_cv_rmse, key=single_cv_rmse.get)
    selected_strategy = "single"
    selected_names = [best_single]
    selected_weights = np.array([1.0])
    if blend_cv_rmse < single_cv_rmse[best_single] * 0.995:
        selected_strategy = "weighted_ensemble"
        selected_names = model_order
        selected_weights = optimized_weights

    baseline_prediction = np.full(len(y_holdout), float(y_train.median()))
    records: list[dict[str, Any]] = []
    records.append(
        {
            "model": "median_baseline",
            "cv_rmse": np.nan,
            **regression_metrics(y_holdout.to_numpy(), baseline_prediction),
        }
    )
    for name in model_order:
        records.append(
            {
                "model": name,
                "cv_rmse": single_cv_rmse[name],
                **regression_metrics(y_holdout.to_numpy(), holdout_predictions[name]),
            }
        )

    blend_holdout = np.average(
        np.vstack([holdout_predictions[name] for name in model_order]),
        axis=0,
        weights=optimized_weights,
    )
    records.append(
        {
            "model": "weighted_ensemble",
            "cv_rmse": blend_cv_rmse,
            **regression_metrics(y_holdout.to_numpy(), blend_holdout),
        }
    )
    comparison = pd.DataFrame(records).sort_values("rmse").reset_index(drop=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nValidation results (holdout is not used to choose blend weights):")
    print(comparison.to_string(index=False, formatters={
        "cv_rmse": lambda value: "-" if pd.isna(value) else f"{value:,.2f}",
        "rmse": "{:,.2f}".format,
        "mae": "{:,.2f}".format,
        "r2": "{:.4f}".format,
    }))
    print(f"\nSelected from CV/OOF only: {selected_strategy} ({', '.join(selected_names)})")

    final_components: list[dict[str, Any]] = []
    for name, weight in zip(selected_names, selected_weights):
        fitted = fit_candidate(
            name,
            best_params[name],
            all_features,
            target,
            seed=seed,
            jobs=jobs,
        )
        final_components.append({**fitted, "weight": float(weight)})

    serializable_comparison = comparison.astype(object).where(pd.notna(comparison), None)
    metadata = {
        "selected_strategy": selected_strategy,
        "selected_models": selected_names,
        "weights": {name: float(weight) for name, weight in zip(selected_names, selected_weights)},
        "best_parameters": best_params,
        "cv_rmse": single_cv_rmse,
        "ensemble_oof_rmse": blend_cv_rmse,
        "ensemble_minimum_cv_gain": 0.005,
        "validation_metrics": serializable_comparison.to_dict(orient="records"),
        "seed": seed,
        "folds": folds,
        "tuning_rows": len(x_tune),
        "optuna_trials_per_model": trials,
        "feature_columns": list(FEATURE_COLUMNS),
        "categorical_columns": list(CATEGORICAL_COLUMNS),
        **feature_metadata(training),
    }
    bundle = {
        "bundle_version": 1,
        "strategy": selected_strategy,
        "models": final_components,
        "metadata": metadata,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    write_json(OUTPUT_DIR / "metrics.json", metadata)

    test_data = load_test_data(test_path)
    sample = normalize_frame(pd.read_csv(sample_path))
    if ID_COLUMN not in sample or sample[ID_COLUMN].duplicated().any():
        raise ValueError("Sample submission must include unique IDs.")
    if set(test_data[ID_COLUMN]) != set(sample[ID_COLUMN]):
        raise ValueError("Test IDs do not match the sample submission IDs.")
    test_data = test_data.set_index(ID_COLUMN).loc[sample[ID_COLUMN]].reset_index()
    test_predictions = np.clip(
        np.average(
            np.vstack([predict_candidate(item, feature_frame(test_data)) for item in final_components]),
            axis=0,
            weights=selected_weights,
        ),
        a_min=0.0,
        a_max=None,
    )
    submission = pd.DataFrame({ID_COLUMN: test_data[ID_COLUMN], TARGET_COLUMN: test_predictions})
    if submission.columns.tolist() != [ID_COLUMN, TARGET_COLUMN]:
        raise RuntimeError("Prediction output columns do not match the sample submission schema.")
    submission.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    print(f"\nSaved model: {MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Saved metrics: {(OUTPUT_DIR / 'metrics.json').relative_to(PROJECT_ROOT)}")
    print(f"Saved test predictions: {(OUTPUT_DIR / 'test_predictions.csv').relative_to(PROJECT_ROOT)}")
    return {"bundle": bundle, "comparison": comparison, "submission": submission}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH, help="Training CSV path")
    parser.add_argument("--test", type=Path, default=TEST_PATH, help="Test CSV path")
    parser.add_argument(
        "--sample-submission", type=Path, default=SAMPLE_SUBMISSION_PATH,
        help="Sample submission CSV path",
    )
    parser.add_argument("--trials", type=int, default=20, help="Total Optuna trials per model")
    parser.add_argument("--folds", type=int, default=3, help="Cross-validation folds")
    parser.add_argument(
        "--tuning-rows", type=int, default=8000,
        help="Stratified rows used for Optuna and blend-weight search",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--jobs", type=int, default=None, help="CPU threads per model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_training(
        train_path=args.train,
        test_path=args.test,
        sample_path=args.sample_submission,
        trials=args.trials,
        folds=args.folds,
        tuning_rows=args.tuning_rows,
        seed=args.seed,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
