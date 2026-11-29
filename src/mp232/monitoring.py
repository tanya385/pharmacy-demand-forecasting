"""Monitoring and retraining (PROBLEM.md section 7).

1. PSI for every numeric column: cleaned train.csv vs later.csv, 10 bins.
2. v1's MAE on later.csv for each locality.
3. Sort later.csv by date; v2 = same pipeline as v1, trained on train + first 70%.
   Compare v1 and v2 on the last 30%.
4. Promote v2 only if its MAE is at least 5% lower. Register v2 as version 2
   either way; move the @champion alias only on promote.

Run from the repo root, AFTER Tanya has registered v1 and saved models/model.joblib,
and after `python -m mp232.cleaning`:
    PYTHONPATH=src python -m mp232.monitoring
"""
import hashlib
import sys

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from mp232.data_checks import load_params


def psi(expected, actual, bins=10):
    """Population Stability Index, with 10 decile bins taken from the train data."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf  # later values outside train's range still count
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)  # an empty bin would give log(0)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(train, later, columns, bins=10):
    return {c: round(psi(train[c], later[c], bins), 4) for c in columns}


def mae_by_group(model, df, features, target, group):
    return {str(g): round(float(mean_absolute_error(part[target], model.predict(part[features]))), 3)
            for g, part in df.groupby(group)}


def split_by_date(later, date_col, fit_share=0.7):
    """Oldest 70% to train v2, newest 30% to check: train on the past, test on the future."""
    later = later.sort_values(date_col, kind="stable").reset_index(drop=True)
    cut = int(len(later) * fit_share)
    return later.iloc[:cut], later.iloc[cut:]


def decide(mae_v1, mae_v2, better_by=0.05):
    """The client's rule: promote only if v2's MAE is at least 5% lower than v1's."""
    return "promote" if mae_v2 <= (1 - better_by) * mae_v1 else "keep"


def run(train, later, v1, p):
    """All the numbers for findings.yaml, plus the fitted v2. No files, no MLflow."""
    num, target = p["numeric_features"], p["target"]
    features = num + p["text_columns"]  # the same 8 columns, in the same order, as the API
    m = p["monitoring"]

    psis = psi_table(train, later, num, m["psi_bins"])
    by_group = mae_by_group(v1, later, features, target, p["group_column"])

    fit_part, check = split_by_date(later, p["date_column"], m["later_fit_share"])
    both = pd.concat([train, fit_part], ignore_index=True)
    v2 = clone(v1).fit(both[features], both[target])  # clone = same pipeline and settings, untrained

    mae_v1 = round(float(mean_absolute_error(check[target], v1.predict(check[features]))), 3)
    mae_v2 = round(float(mean_absolute_error(check[target], v2.predict(check[features]))), 3)
    result = {
        "psi": psis,
        "most_drifted_feature": max(psis, key=psis.get),
        "mae_by_group": by_group,
        "worst_served_group": max(by_group, key=by_group.get),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "decision": decide(mae_v1, mae_v2, m["promote_if_better_by"]),
    }
    return result, v2


def register_v2(v2, result, p):
    """Log v2 to MLflow, register it (version 2), and move @champion only on promote."""
    import mlflow  # imported here so the tests do not need MLflow
    from mlflow import MlflowClient

    cfg = p["mlflow"]
    name = cfg["registered_model_name"]
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{name}'")
    if not versions:
        sys.exit(f"no registered model '{name}': Tanya must register v1 first")
    if len(versions) >= 2:
        sys.exit(f"'{name}' already has {len(versions)} versions: v2 is done, not running again")

    mlflow.set_experiment(cfg["experiment_name"])
    with open(p["data"]["train"], "rb") as f:
        data_sha256 = hashlib.sha256(f.read()).hexdigest()
    with mlflow.start_run(run_name="v2-retrain"):
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("trained_on", "train_clean + first 70% of later (by date)")
        mlflow.log_param("decision", result["decision"])
        mlflow.log_metric("mae_v1_check", result["mae_v1_on_check"])
        mlflow.log_metric("mae_v2_check", result["mae_v2_on_check"])
        for col, value in result["psi"].items():
            mlflow.log_metric(f"psi_{col}", value)
        info = mlflow.sklearn.log_model(v2, name="model", registered_model_name=name,
                                        serialization_format="cloudpickle")
    version = int(info.registered_model_version)
    if result["decision"] == "promote":
        client.set_registered_model_alias(name, "champion", version)
        joblib.dump(v2, p["model_path"])  # the API serves this file
    return version


def write_findings(result, p, version):
    path = p["findings_template"]
    with open(path) as f:
        findings = yaml.safe_load(f)
    findings["monitoring"] = result  # only the monitoring part; other parts stay as they are
    if result["decision"] == "promote":
        findings.setdefault("tracking", {})["champion_version"] = version  # @champion moved to v2
    with open(path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)


def main(params_path="params.yaml"):
    p = load_params(params_path)
    train = pd.read_csv(p["data"]["clean_train"])
    later = pd.read_csv(p["data"]["clean_later"])
    # joblib runs code from the file: only load our own model from this repo
    v1 = joblib.load(p["model_path"])

    result, v2 = run(train, later, v1, p)
    version = register_v2(v2, result, p)
    write_findings(result, p, version)
    print(yaml.safe_dump({"monitoring": result}, sort_keys=False))
    print(f"v2 registered as version {version}; decision: {result['decision']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
