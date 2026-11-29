"""Model building: tune an XGBoost classifier, track experiments with MLflow and save the best model."""
import json
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import requests
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(os.environ.get("SPLITS_DIR", "."))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "tourism_project/deployment"))
MODEL_NAME = "tourism_model.joblib"
RANDOM_STATE = 42

# ---------------------------------------------------------------- MLflow setup
tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
try:
    requests.get(tracking_uri, timeout=3)
except Exception:
    tracking_uri = "sqlite:///mlflow.db"  # fall back to a local store if no server is running
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("tourism-package-prediction")
print("MLflow tracking URI:", tracking_uri)

# ------------------------------------------------------------------- Load data
Xtrain = pd.read_csv(DATA_DIR / "Xtrain.csv")
Xtest = pd.read_csv(DATA_DIR / "Xtest.csv")
ytrain = pd.read_csv(DATA_DIR / "ytrain.csv").squeeze("columns")
ytest = pd.read_csv(DATA_DIR / "ytest.csv").squeeze("columns")
print(f"Train: {Xtrain.shape}, Test: {Xtest.shape}")

numeric_features = Xtrain.select_dtypes(include="number").columns.tolist()
categorical_features = Xtrain.select_dtypes(exclude="number").columns.tolist()

# ------------------------------------------------------------ Model definition
preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_features),
    (make_pipeline(SimpleImputer(strategy="most_frequent"),
                   OneHotEncoder(handle_unknown="ignore")), categorical_features),
)

# The purchase class is the minority (~19%), so weight it to improve recall
class_weight = float((ytrain == 0).sum() / (ytrain == 1).sum())
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1
)
model_pipeline = make_pipeline(preprocessor, xgb_model)

param_grid = {
    "xgbclassifier__n_estimators": [100, 200, 300],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__colsample_bytree": [0.6, 0.8],
    "xgbclassifier__reg_lambda": [1, 5],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid_search = GridSearchCV(model_pipeline, param_grid, cv=cv, scoring="f1", n_jobs=-1)

with mlflow.start_run(run_name="xgboost-gridsearch"):
    grid_search.fit(Xtrain, ytrain)

    # Log every tuned parameter combination as a nested run
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(run_name=f"trial-{i}", nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    best_model = grid_search.best_estimator_
    mlflow.log_params({f"best_{k}": v for k, v in grid_search.best_params_.items()})
    mlflow.log_metric("best_cv_f1", grid_search.best_score_)

    # ------------------------------------------------------------- Evaluation
    metrics = {}
    for name, X, y in [("train", Xtrain, ytrain), ("test", Xtest, ytest)]:
        pred = best_model.predict(X)
        proba = best_model.predict_proba(X)[:, 1]
        metrics.update({
            f"{name}_accuracy": float(accuracy_score(y, pred)),
            f"{name}_precision": float(precision_score(y, pred)),
            f"{name}_recall": float(recall_score(y, pred)),
            f"{name}_f1": float(f1_score(y, pred)),
            f"{name}_roc_auc": float(roc_auc_score(y, proba)),
        })
    mlflow.log_metrics(metrics)

    print("Best parameters:", grid_search.best_params_)
    print(f"Best CV F1: {grid_search.best_score_:.4f}")
    print("\nTest classification report:")
    print(classification_report(ytest, best_model.predict(Xtest), target_names=["No purchase", "Purchase"]))
    print({k: round(v, 4) for k, v in metrics.items()})

    # --------------------------------------------------------------- Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / MODEL_NAME
    joblib.dump(best_model, model_path)
    summary = {
        "best_params": {k.replace("xgbclassifier__", ""): v for k, v in grid_search.best_params_.items()},
        "best_cv_f1": grid_search.best_score_,
        **metrics,
    }
    (MODEL_DIR / "model_metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    mlflow.log_artifact(str(model_path))
    mlflow.log_artifact(str(MODEL_DIR / "model_metrics.json"))
    print(f"\nSaved best model to {model_path}")
