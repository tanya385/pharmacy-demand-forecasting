"""Tests for Aaditya's part: monitoring maths, the CI file and the Kubernetes files.
Tiny made-up data only, so CI needs no CSV, no model file and no MLflow."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LinearRegression

from mp232.monitoring import decide, mae_by_group, psi, run, split_by_date

ROOT = Path(__file__).resolve().parents[1]


def test_psi_same_data_is_zero_and_shift_is_big():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 1000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)
    assert psi(x, x + 60) > 0.25          # big drift by the usual rule of thumb


@pytest.mark.parametrize("v1,v2,expected", [
    (100, 95, "promote"),                 # exactly 5% lower counts
    (100, 95.5, "keep"),                  # only 4.5% lower
    (100, 120, "keep"),                   # worse
])
def test_promotion_rule(v1, v2, expected):
    assert decide(v1, v2) == expected


def test_split_is_by_date_70_30():
    df = pd.DataFrame({"date": [f"2026-07-{d:02d}" for d in range(10, 0, -1)]})
    fit, check = split_by_date(df, "date")
    assert len(fit) == 7 and len(check) == 3
    assert fit["date"].max() < check["date"].min()   # the past trains, the future checks


def test_mae_by_group():
    class Const:
        def predict(self, X):
            return np.full(len(X), 10.0)
    df = pd.DataFrame({"g": ["A", "A", "B"], "x": [0, 0, 0], "y": [10, 12, 30]})
    assert mae_by_group(Const(), df, ["x"], "y", "g") == {"A": 1.0, "B": 20.0}


def test_run_gives_every_findings_key():
    p = {"numeric_features": ["a", "b"], "text_columns": [], "target": "y",
         "group_column": "g", "date_column": "date",
         "monitoring": {"psi_bins": 10, "later_fit_share": 0.7, "promote_if_better_by": 0.05}}
    rng = np.random.default_rng(1)

    def frame(n, shift):
        a, b = rng.uniform(0, 10, n), rng.uniform(0, 10, n) + shift
        return pd.DataFrame({"a": a, "b": b, "y": 3 * a + b, "g": rng.choice(["X", "Y"], n),
                             "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d")})
    train, later = frame(200, 0), frame(100, 20)
    v1 = LinearRegression().fit(train[["a", "b"]], train["y"])
    result, v2 = run(train, later, v1, p)
    assert set(result) == {"psi", "most_drifted_feature", "mae_by_group", "worst_served_group",
                           "mae_v1_on_check", "mae_v2_on_check", "decision"}
    assert result["most_drifted_feature"] == "b"
    assert result["decision"] == decide(result["mae_v1_on_check"], result["mae_v2_on_check"])


def test_ci_runs_pytest_on_push():
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    assert text.startswith("on:") and "true:" not in text   # handbook: must START with the key on:
    ci = yaml.safe_load(text)
    triggers = ci[True]                              # PyYAML reads the key on as True
    assert "push" in triggers
    steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["test"]["steps"])
    assert "pip install -r requirements.txt" in steps and "pytest" in steps


def test_k8s_matches_problem_md():
    dep = yaml.safe_load((ROOT / "k8s/deployment.yaml").read_text())
    svc = yaml.safe_load((ROOT / "k8s/service.yaml").read_text())
    pod = dep["spec"]["template"]
    c = pod["spec"]["containers"][0]
    assert dep["metadata"]["name"] == "mp232-api" and svc["metadata"]["name"] == "mp232-svc"
    assert dep["spec"]["replicas"] == 2 and c["image"] == "mp232-api:1.0"
    assert c["ports"][0]["containerPort"] == 8000
    assert svc["spec"]["ports"][0]["port"] == 80 and svc["spec"]["ports"][0]["targetPort"] == 8000
    assert dep["spec"]["selector"]["matchLabels"] == pod["metadata"]["labels"]
    assert svc["spec"]["selector"].items() <= pod["metadata"]["labels"].items()
    for probe in ("readinessProbe", "livenessProbe"):
        assert c[probe]["httpGet"] == {"path": "/health", "port": 8000}
    assert c["livenessProbe"]["initialDelaySeconds"] > c["readinessProbe"]["initialDelaySeconds"]
