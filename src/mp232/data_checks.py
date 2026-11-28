"""Find the seven kinds of data problem from the handbook (section 7).

Every number written to reports/findings.yaml comes from these functions.
Run from the repo root:  python -m mp232.data_checks
"""
import sys

import numpy as np
import pandas as pd
import yaml

SENTINELS = [-1, -9, -99, -999, -9999, 99, 999, 9999, 99999]
# exact unit conversions the handbook allows, plus percent<->fraction (100)
FACTORS = [10, 12, 60, 100, 1000]


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def find_leaking_column(train, holdout, target):
    """A column that is missing from the holdout file AND tracks the target."""
    for col in train.columns:
        if col == target or col in holdout.columns:
            continue
        if not pd.api.types.is_numeric_dtype(train[col]):
            continue
        # rank (Spearman) correlation, so the 10x target typos cannot hide it;
        # done by hand with .rank() so we do not need scipy
        rho = train[col].rank().corr(train[target].rank())
        if abs(rho) > 0.95:
            return {"present": True, "column": col}
    return {"present": False, "column": None}


def find_unit_mixup(train, numeric_cols, group_col, tol=0.15):
    """One group's mean is an exact unit factor bigger or smaller than the rest."""
    for col in numeric_cols:
        means = train.groupby(group_col)[col].mean()
        for group, m in means.items():
            others = means.drop(group).mean()
            if others == 0 or m == 0:
                continue
            ratio = m / others  # wrong value = right value x ratio
            for f in FACTORS:
                for factor in (f, 1 / f):
                    if abs(ratio / factor - 1) < tol:
                        # 1/100 is written as 0.01, not 0.010000000000000002
                        return {"present": True, "column": col,
                                "group_value": group,
                                "factor": float(round(factor, 6))}
    return {"present": False, "column": None, "group_value": None, "factor": None}


def find_sentinel_value(train, numeric_cols, min_count=3):
    best = None
    for col in numeric_cols:
        counts = train[col].value_counts()
        for v in SENTINELS:
            n = int(counts.get(v, 0))
            rest = train.loc[train[col] != v, col]
            # a real sentinel sits outside the range of the real readings;
            # 99 flu cases in a column that runs 0..200 is just a normal number
            outside = v < rest.min() or v > rest.max()
            if n >= min_count and outside and (best is None or n > best["count"]):
                best = {"present": True, "column": col, "value": v, "count": n}
    return best or {"present": False, "column": None, "value": None, "count": None}


def find_duplicate_rows(train, id_col):
    # ignore the id: a re-typed copy can get a new record_id
    n = int(train.drop(columns=[id_col]).duplicated().sum())
    return {"present": n > 0, "count": n if n else None}


def find_stuck_sensor(train, numeric_cols, date_col, min_rows=20, min_days=7):
    """Longest run of identical values in date order, per numeric column."""
    s = train.sort_values([date_col]).reset_index(drop=True)
    best = None
    for col in numeric_cols:
        run_id = (s[col] != s[col].shift()).cumsum()
        sizes = run_id.value_counts()
        longest = sizes.idxmax()
        rows = s[run_id == longest]
        days = rows[date_col].nunique()
        if len(rows) >= min_rows and days >= min_days:
            if best is None or len(rows) > best[1]:
                best = ({"present": True, "column": col,
                         "start_date": str(rows[date_col].min()),
                         "end_date": str(rows[date_col].max())}, len(rows))
    return best[0] if best else {"present": False, "column": None,
                                 "start_date": None, "end_date": None}


def typo_threshold(y, min_gap=1.5, max_share=0.05):
    """Value just above the first big jump in the sorted target, or None.

    Walking up from the median, normal values grow by a fraction of a percent
    each step. The first step that jumps by `min_gap` times or more is the empty
    gap; everything above it is a typo, if that is only a few rows.
    """
    v = np.sort(y.dropna().to_numpy())
    v = v[v > 0]
    top = v[len(v) // 2:]  # only look for the gap in the upper half
    ratios = top[1:] / top[:-1]
    big = np.flatnonzero(ratios >= min_gap)
    if len(big) == 0:
        return None
    i = int(big[0])
    above = len(top) - (i + 1)
    if above <= max_share * len(v):
        return float(top[i + 1])
    return None


def find_target_typos(train, target):
    t = typo_threshold(train[target])
    if t is None:
        return {"present": False, "count": None}
    return {"present": True, "count": int((train[target] >= t).sum())}


def normalise_text(x):
    return str(x).strip().lower().rstrip(".").replace("-", " ").replace("_", " ")


def map_to_levels(values, clean_levels):
    """Map messy spellings to the clean levels from later.csv (prefix match)."""
    clean = {normalise_text(c): c for c in clean_levels}
    out = {}
    for raw in values:
        n = normalise_text(raw)
        hits = [c for k, c in clean.items() if k == n or (n and k.startswith(n))]
        out[raw] = hits[0] if len(hits) == 1 else raw
    return out


def find_spelling_variants(train, later, text_cols):
    for col in text_cols:
        raw = train[col].dropna().unique()
        mapping = map_to_levels(raw, later[col].dropna().unique())
        levels = len(set(mapping.values()))
        if len(raw) > levels:
            return {"present": True, "column": col, "true_levels": levels}
    return {"present": False, "column": None, "true_levels": None}


def run_all(train, later, holdout, p):
    num = p["numeric_features"]
    return {
        "leaking_column": find_leaking_column(train, holdout, p["target"]),
        "unit_mixup": find_unit_mixup(train, num, p["group_column"]),
        "sentinel_value": find_sentinel_value(train, num),
        "duplicate_rows": find_duplicate_rows(train, p["id_column"]),
        "stuck_sensor": find_stuck_sensor(train, num, p["date_column"]),
        "target_typos": find_target_typos(train, p["target"]),
        "spelling_variants": find_spelling_variants(train, later, p["text_columns"]),
    }


def main(params_path="params.yaml"):
    p = load_params(params_path)
    d = p["data"]
    train, later, holdout = (pd.read_csv(d[k]) for k in ("train", "later", "holdout"))
    issues = run_all(train, later, holdout, p)
    print(yaml.safe_dump({"data_issues": issues}, sort_keys=False))

    # write only the data part; keep every other key of the form as it is
    with open(p["findings_template"]) as f:
        findings = yaml.safe_load(f)
    findings["data_issues"] = issues
    with open(p["findings_template"], "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)
    print(f"written to {p['findings_template']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
