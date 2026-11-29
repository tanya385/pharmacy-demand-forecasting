"""Data contract checks (data lead): the committed holdout file, the DVC pointers
and the predictions all agree with params.yaml. Reads only committed files."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())
FEATURES = PARAMS["numeric_features"] + PARAMS["text_columns"]


def test_holdout_has_the_8_features_and_no_target_or_leak():
    holdout = pd.read_csv(ROOT / PARAMS["data"]["holdout"])
    assert set(FEATURES) <= set(holdout.columns)
    assert PARAMS["target"] not in holdout.columns
    assert "units_billed_in_gst_return" not in holdout.columns   # the leaking column
    assert holdout[PARAMS["id_column"]].is_unique


def test_raw_csvs_are_tracked_by_dvc_not_git():
    for name in ("train", "later"):
        csv = Path(PARAMS["data"][name]).name
        pointer = yaml.safe_load((ROOT / "data/raw" / f"{csv}.dvc").read_text())
        out = pointer["outs"][0]
        assert out["path"] == csv and len(out["md5"]) == 32
    ignored = (ROOT / "data/raw/.gitignore").read_text()
    assert "/train.csv" in ignored and "/later.csv" in ignored


def test_predictions_cover_every_holdout_row():
    preds_path = ROOT / "predictions/holdout_predictions.csv"
    if not preds_path.exists():   # made in the last step of the pipeline
        return
    holdout = pd.read_csv(ROOT / PARAMS["data"]["holdout"])
    preds = pd.read_csv(preds_path)
    assert list(preds.columns) == [PARAMS["id_column"], "prediction"]
    assert preds[PARAMS["id_column"]].tolist() == holdout[PARAMS["id_column"]].tolist()
    assert preds["prediction"].notna().all()
