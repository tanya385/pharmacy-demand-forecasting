"""Training and MLflow tracking (PROBLEM.md section 6). Tanya's part.

1. Read the cleaned train (made by `python -m mp232.cleaning`).
2. Split it BY DATE: oldest 80% to fit, newest 20% to validate (train on the past,
   test on the future, the same idea Aaditya uses for v2).
3. Try 4 candidate models. Each one is a separate MLflow run that logs
   data_sha256, its settings and its validation MAE.
4. The run with the lowest MAE wins. Refit it on ALL the cleaned train, register it
   as version 1 of `mp232-units-sold`, give it the alias @champion, and save the
   same model to models/model.joblib for the API.
5. Fill the `tracking:` part of reports/findings.yaml.

Run from the repo root:
    PYTHONPATH=src python -m mp232.train
"""
import hashlib
import os
import sys

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp232.data_checks import load_params

# name -> (model, the settings we log to MLflow)
CANDIDATES = {
    "linear_regression": (LinearRegression(), {}),
    "ridge": (Ridge(alpha=1.0), {"alpha": 1.0}),
    "random_forest": (RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1),
                      {"n_estimators": 300, "max_depth": 12}),
    "gradient_boosting": (GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                    random_state=42),
                          {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3}),
}


def feature_columns(p):
    """The same 8 raw columns, in the same order, as the API and monitoring.py."""
    return p["numeric_features"] + p["text_columns"]


def build_pipeline(model, p):
    """Raw columns in, prediction out. The API sends raw values, so all the
    preprocessing lives inside the pipeline (no separate scaler file to forget)."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), p["numeric_features"]),
        # handle_unknown="ignore": a new shop type at serving time gives zeros, not a crash
        ("cat", OneHotEncoder(handle_unknown="ignore"), p["text_columns"]),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def split_by_date(df, date_col, fit_share=0.8):
    """Oldest 80% to fit, newest 20% to validate."""
    df = df.sort_values(date_col, kind="stable").reset_index(drop=True)
    cut = int(len(df) * fit_share)
    return df.iloc[:cut], df.iloc[cut:]


def evaluate_candidates(train, p, candidates=CANDIDATES):
    """Fit every candidate on the fit part and score it on the validation part.
    Returns {name: validation MAE}. No MLflow here, so the tests can call it."""
    X, y = feature_columns(p), p["target"]
    fit_part, val = split_by_date(train, p["date_column"])
    scores = {}
    for name, (model, _) in candidates.items():
        pipe = build_pipeline(model, p).fit(fit_part[X], fit_part[y])
        scores[name] = round(float(mean_absolute_error(val[y], pipe.predict(val[X]))), 3)
    return scores


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_tracking(p, experiment_name, best_run_id, model_name, version):
    path = p["findings_template"]
    with open(path) as f:
        findings = yaml.safe_load(f)
    findings["tracking"] = {  # only the tracking part; data and monitoring parts stay as they are
        "experiment_name": experiment_name,
        "best_run_id": best_run_id,
        "registered_model_name": model_name,
        "champion_version": version,
    }
    with open(path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)


def main(params_path="params.yaml"):
    import mlflow  # imported here so the tests do not need MLflow
    from mlflow import MlflowClient

    p = load_params(params_path)
    cfg = p["mlflow"]
    name, X, y = cfg["registered_model_name"], feature_columns(p), p["target"]

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = MlflowClient()
    if client.search_model_versions(f"name='{name}'"):
        sys.exit(f"'{name}' is already registered: v1 is done. Delete mlflow.db only if you "
                 "really want to start again from zero.")

    train = pd.read_csv(p["data"]["clean_train"])
    data_sha256 = file_sha256(p["data"]["train"])  # fingerprint of the raw data, as in monitoring.py
    scores = evaluate_candidates(train, p)

    mlflow.set_experiment(cfg["experiment_name"])
    run_ids = {}
    for model_name, (_, settings) in CANDIDATES.items():
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("validation", "newest 20% of cleaned train, by date")
            mlflow.log_params(settings)
            mlflow.log_metric("mae", scores[model_name])
            run_ids[model_name] = run.info.run_id
        print(f"{model_name:18s} validation MAE = {scores[model_name]}")

    best = min(scores, key=scores.get)
    best_run_id = run_ids[best]
    print(f"best: {best} (MAE {scores[best]}), run {best_run_id}")

    # refit the winner on ALL the cleaned train; monitoring.py clones exactly this pipeline for v2
    final = build_pipeline(CANDIDATES[best][0], p).fit(train[X], train[y])
    with mlflow.start_run(run_id=best_run_id):  # attach the model to the winning run
        info = mlflow.sklearn.log_model(final, name="model", registered_model_name=name,
                                        serialization_format="cloudpickle")
    version = int(info.registered_model_version)
    client.set_registered_model_alias(name, "champion", version)

    os.makedirs(os.path.dirname(p["model_path"]), exist_ok=True)
    joblib.dump(final, p["model_path"])  # the API serves this file
    write_tracking(p, cfg["experiment_name"], best_run_id, name, version)
    print(f"registered '{name}' version {version} @champion; saved {p['model_path']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
