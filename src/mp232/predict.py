"""Holdout predictions with the FINAL champion (PROBLEM.md section 8). Tanya's part.

Run AFTER Aaditya's monitoring step. If v2 was promoted, monitoring.py has already
overwritten models/model.joblib with v2 and set tracking.champion_version: 2 in
findings.yaml, so this file always serves whatever @champion is now.

We load models/model.joblib (committed to git) rather than the MLflow artifact,
because the MLflow artifact folder (mlruns/) is git-ignored and is not on your laptop.

Run from the repo root:
    PYTHONPATH=src python -m mp232.predict
Writes predictions/holdout_predictions.csv with columns record_id, prediction.
"""
import os
import sys

import joblib
import pandas as pd
import yaml

from mp232.data_checks import load_params
from mp232.train import feature_columns

OUT_PATH = "predictions/holdout_predictions.csv"


def make_predictions(model, holdout, p):
    """One row per holdout row, same order, columns record_id and prediction."""
    preds = model.predict(holdout[feature_columns(p)])
    return pd.DataFrame({p["id_column"]: holdout[p["id_column"]].values,
                         "prediction": [round(float(x), 3) for x in preds]})


def main(params_path="params.yaml"):
    p = load_params(params_path)
    with open(p["findings_template"]) as f:
        version = (yaml.safe_load(f).get("tracking") or {}).get("champion_version")
    if version is None:
        sys.exit("tracking.champion_version is empty: run train.py (and monitoring) first")

    holdout = pd.read_csv(p["data"]["holdout"])
    # joblib runs code from the file: only load our own model from this repo
    model = joblib.load(p["model_path"])
    out = make_predictions(model, holdout, p)

    assert len(out) == len(holdout), "one prediction per holdout row"
    assert out[p["id_column"]].tolist() == holdout[p["id_column"]].tolist(), "ids must match"
    assert out["prediction"].notna().all(), "no blank predictions"

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"champion version {version}: wrote {len(out)} predictions to {OUT_PATH}")


if __name__ == "__main__":
    main(*sys.argv[1:])
