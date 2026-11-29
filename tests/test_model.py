"""Tests for Tanya's part: the pipeline, the date split, model choice and predictions.
Tiny made-up data only, so CI needs no CSV, no model file and no MLflow."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from mp232.data_checks import load_params
from mp232.predict import make_predictions
from mp232.train import build_pipeline, evaluate_candidates, feature_columns, split_by_date

P = load_params(Path(__file__).resolve().parents[1] / "params.yaml")


def fake_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"),
        "flu_cases_reported": rng.integers(0, 200, n),
        "temp_c": rng.uniform(5, 38, n),
        "nearby_clinics": rng.integers(0, 15, n),
        "discount_pct": rng.uniform(0, 25, n),
        "stock_lines": rng.integers(1000, 5000, n),
        "distance_to_hospital_km": rng.uniform(0.5, 10, n),
        "shop_type": rng.choice(["chain", "independent", "hospital_store"], n),
        "locality": rng.choice(["Old Town", "New Town", "Cantonment"], n),
    })
    df["units_sold"] = 50 + 0.8 * df["flu_cases_reported"] + rng.normal(0, 2, n)
    return df


def test_pipeline_takes_the_8_raw_columns():
    df = fake_data()
    pipe = build_pipeline(Ridge(), P).fit(df[feature_columns(P)], df["units_sold"])
    assert len(feature_columns(P)) == 8
    assert pipe.predict(df[feature_columns(P)].head(3)).shape == (3,)


def test_unknown_category_does_not_crash():
    df = fake_data()
    pipe = build_pipeline(Ridge(), P).fit(df[feature_columns(P)], df["units_sold"])
    row = df[feature_columns(P)].head(1).assign(shop_type="brand_new_type")
    assert np.isfinite(pipe.predict(row)).all()


def test_split_is_by_date_80_20():
    df = fake_data().sample(frac=1, random_state=1)  # shuffled on purpose
    fit, val = split_by_date(df, "date")
    assert len(fit) == 48 and len(val) == 12
    assert fit["date"].max() < val["date"].min()   # the past fits, the future validates


def test_best_model_has_lowest_mae():
    # units_sold is linear in flu cases, so a linear model must beat "always predict the mean"
    from sklearn.dummy import DummyRegressor
    scores = evaluate_candidates(fake_data(), P, {"linear": (LinearRegression(), {}),
                                                  "mean": (DummyRegressor(), {})})
    assert min(scores, key=scores.get) == "linear"


def test_predictions_keep_ids_and_order():
    df = fake_data()
    model = build_pipeline(Ridge(), P).fit(df[feature_columns(P)], df["units_sold"])
    holdout = df.drop(columns=["units_sold"]).head(10)
    out = make_predictions(model, holdout, P)
    assert list(out.columns) == ["record_id", "prediction"]
    assert out["record_id"].tolist() == holdout["record_id"].tolist()
