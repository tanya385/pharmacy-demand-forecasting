"""Clean train.csv using what data_checks found.

Run from the repo root:  python -m mp232.cleaning
Writes data/processed/train_clean.csv and later_clean.csv (both git-ignored).
"""
import os
import sys

import numpy as np
import pandas as pd

from mp232.data_checks import load_params, map_to_levels, run_all, typo_threshold


def clean(df, issues, p, later=None):
    """Return a cleaned copy of df. `issues` is the output of run_all()."""
    df = df.copy()
    target = p["target"]

    # 1. leaking column: not known at prediction time, so it must go
    leak = issues["leaking_column"]
    if leak["present"]:
        df = df.drop(columns=[leak["column"]])

    # 2. duplicates: keep the first copy (record_id ignored, as in the check)
    if issues["duplicate_rows"]["present"]:
        df = df[~df.drop(columns=[p["id_column"]]).duplicated()]

    # 3. spelling variants: map to the clean levels from later.csv
    sv = issues["spelling_variants"]
    if sv["present"] and later is not None:
        col = sv["column"]
        df[col] = df[col].map(map_to_levels(df[col].unique(), later[col].unique()))

    # 4. unit mixup: divide the affected group back to the right unit
    um = issues["unit_mixup"]
    if um["present"]:
        rows = df[p["group_column"]] == um["group_value"]
        df.loc[rows, um["column"]] = df.loc[rows, um["column"]] / um["factor"]

    # 5. sentinel: it means "blank", so make it a real blank
    sn = issues["sentinel_value"]
    if sn["present"]:
        df[sn["column"]] = df[sn["column"]].replace(sn["value"], np.nan)

    # 6. stuck sensor: those readings are not real. We drop the rows instead of
    #    filling them: filling 117 rows with one number would just make a new
    #    stuck run, and temp_c matters for the target (correlation about -0.2)
    st = issues["stuck_sensor"]
    if st["present"]:
        d = df[p["date_column"]]
        df = df[~((d >= st["start_date"]) & (d <= st["end_date"]))]

    # 7. target typos: typed with an extra zero, so divide by 10
    if issues["target_typos"]["present"]:
        t = typo_threshold(df[target])
        if t is not None:
            df.loc[df[target] >= t, target] = df.loc[df[target] >= t, target] / 10

    # blanks from step 5: fill with the median of the real values,
    # so the model and the API never see NaN
    for col in p["numeric_features"]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df.reset_index(drop=True)


def main(params_path="params.yaml"):
    p = load_params(params_path)
    d = p["data"]
    train, later, holdout = (pd.read_csv(d[k]) for k in ("train", "later", "holdout"))
    issues = run_all(train, later, holdout, p)
    train_clean = clean(train, issues, p, later)
    # later.csv is clean already; only the leaking column must go
    later_clean = later.drop(columns=[issues["leaking_column"]["column"]],
                             errors="ignore") if issues["leaking_column"]["present"] else later

    # self-check: on the cleaned data, every check must now come back absent
    after = run_all(train_clean, later, holdout, p)
    left = [k for k, v in after.items() if v["present"]]
    assert not left, f"cleaning left these problems: {left}"

    os.makedirs(os.path.dirname(d["clean_train"]), exist_ok=True)
    train_clean.to_csv(d["clean_train"], index=False)
    later_clean.to_csv(d["clean_later"], index=False)
    print(f"train: {len(train)} -> {len(train_clean)} rows, saved {d['clean_train']}")
    print("self-check passed: no data problem left in the cleaned train")
    print(f"later: {len(later_clean)} rows, saved {d['clean_later']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
