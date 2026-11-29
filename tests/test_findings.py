"""Submission checks on reports/findings.yaml (data lead).
Reads only committed files, so CI needs no CSV and no model."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FINDINGS = yaml.safe_load((ROOT / "reports/findings.yaml").read_text())
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())

ISSUES = ["leaking_column", "unit_mixup", "sentinel_value", "duplicate_rows",
          "stuck_sensor", "target_typos", "spelling_variants"]


def test_all_seven_issues_answered():
    issues = FINDINGS["data_issues"]
    assert sorted(issues) == sorted(ISSUES)
    for name in ISSUES:
        assert issues[name]["present"] in (True, False), f"{name}: present must be true or false"


def test_details_filled_only_when_present():
    # the form's rule: details for present problems, null only for absent ones
    for name, answer in FINDINGS["data_issues"].items():
        details = {k: v for k, v in answer.items() if k != "present"}
        if answer["present"]:
            assert all(v is not None for v in details.values()), f"{name} is present but has a null"
        else:
            assert all(v is None for v in details.values()), f"{name} is absent but has details"


def test_named_columns_and_groups_exist():
    # a typo in a column name would score zero, so check against params.yaml
    known = set(PARAMS["numeric_features"] + PARAMS["text_columns"] + [PARAMS["target"]])
    issues = FINDINGS["data_issues"]
    for name in ("unit_mixup", "sentinel_value", "stuck_sensor", "spelling_variants"):
        if issues[name]["present"]:
            assert issues[name]["column"] in known, f"{name}: unknown column"
    if issues["unit_mixup"]["present"]:
        assert issues["unit_mixup"]["group_value"] in FINDINGS["monitoring"]["mae_by_group"]


def test_stuck_sensor_dates_are_in_order():
    stuck = FINDINGS["data_issues"]["stuck_sensor"]
    if stuck["present"]:
        assert str(stuck["start_date"]) <= str(stuck["end_date"])


def test_no_nulls_in_tracking_and_monitoring():
    def leaves(d):
        for v in d.values():
            yield from (leaves(v) if isinstance(v, dict) else [v])
    assert None not in list(leaves(FINDINGS["tracking"]))
    assert None not in list(leaves(FINDINGS["monitoring"]))
    assert FINDINGS["monitoring"]["decision"] in ("promote", "keep")
