"""Tests for the data checks. They build tiny data, so no CSV is needed (CI has none)."""
import pandas as pd

from mp232.cleaning import clean
from mp232.data_checks import (find_duplicate_rows, find_leaking_column,
                               find_sentinel_value, find_spelling_variants,
                               find_stuck_sensor, find_target_typos,
                               find_unit_mixup, run_all)

P = {"target": "y", "id_column": "id", "date_column": "date",
     "group_column": "g", "text_columns": ["g"], "numeric_features": ["a", "b"]}


def make_df(n=60):
    dates = pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "id": [f"R{i}" for i in range(n)], "date": dates,
        "a": [float(i % 17) for i in range(n)],
        "b": [10.0 + (i * 7) % 13 for i in range(n)],
        "g": ["X", "Y", "Z"] * (n // 3),
        "y": [100 + (i * 37) % 200 for i in range(n)],
    })


def test_clean_data_has_no_problems():
    df = make_df()
    issues = run_all(df, df, df.drop(columns=["y"]), P)
    assert not any(v["present"] for v in issues.values())


def test_leak_found():
    df = make_df()
    df["after"] = df["y"] + 1
    assert find_leaking_column(df, df.drop(columns=["y", "after"]), "y") == \
        {"present": True, "column": "after"}


def test_unit_mixup_found():
    df = make_df()
    df.loc[df.g == "Y", "b"] *= 1000
    r = find_unit_mixup(df, ["a", "b"], "g")
    assert (r["column"], r["group_value"], r["factor"]) == ("b", "Y", 1000)


def test_sentinel_and_duplicates_found():
    df = make_df()
    df.loc[:4, "a"] = -999
    assert find_sentinel_value(df, ["a", "b"])["count"] == 5
    dup = pd.concat([df, df.iloc[:3].assign(id=["N1", "N2", "N3"])])
    assert find_duplicate_rows(dup, "id") == {"present": True, "count": 3}


def test_stuck_sensor_found():
    df = make_df()
    df.loc[10:34, "b"] = 42.0
    r = find_stuck_sensor(df, ["a", "b"], "date")
    assert (r["column"], r["start_date"], r["end_date"]) == ("b", df.date[10], df.date[34])


def test_target_typos_found_and_fixed():
    df = make_df()
    df.loc[[3, 7], "y"] *= 10
    assert find_target_typos(df, "y") == {"present": True, "count": 2}
    issues = run_all(df, df, df.drop(columns=["y"]), P)
    assert clean(df, issues, P, df)["y"].max() < 400


def test_spelling_variants_found():
    later = make_df()
    df = later.copy()
    df.loc[0, "g"], df.loc[1, "g"] = "x ", "Y."
    assert find_spelling_variants(df, later, ["g"]) == \
        {"present": True, "column": "g", "true_levels": 3}


def test_clean_drops_stuck_rows_and_fixes_units():
    df = make_df()
    df.loc[10:34, "b"] = 42.0          # stuck
    df.loc[df.g == "Y", "a"] *= 100     # unit mixup on group Y
    issues = run_all(df, df, df.drop(columns=["y"]), P)
    out = clean(df, issues, P, df)
    assert len(out) == len(df) - 25
    assert not any(v["present"] for v in run_all(out, df, df.drop(columns=["y"]), P).values())
