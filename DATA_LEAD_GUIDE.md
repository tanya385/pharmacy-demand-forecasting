# Data lead part (Snehil): what is here and how to explain it

## Files

| File | What it does |
|---|---|
| `src/mp232/__init__.py` | Makes `src/mp232` a package. |
| `src/mp232/data_checks.py` | One function per data problem (7 in all). `python -m mp232.data_checks` prints the results and writes the `data_issues` part of `reports/findings.yaml`. |
| `src/mp232/cleaning.py` | `clean()` fixes `train.csv` using those results. `python -m mp232.cleaning` writes `data/processed/train_clean.csv` and `later_clean.csv`. |
| `params.yaml` | Paths and column names. The code reads it with `yaml.safe_load`. |
| `tests/test_data_checks.py` | 8 pytest tests. They make tiny fake data, so CI does not need the CSVs. |
| `pytest.ini` | Lets pytest import from `src/`. |
| `reports/findings.yaml` | The form from the zip, with the data part filled in by the code. |
| `requirements.txt`, `.gitignore` | Pinned libraries; files git must skip. |
| `README.md` | Group id, problem id and every member's enrolment number (handbook section 5). |

## Set up the repo (Snehil runs this, from their own GitHub account)

```bash
# copy the CSVs from the ORIGINAL zip into data/raw/ (never save them from Excel)
pip install -r requirements.txt dvc   # dvc is not in requirements.txt, to keep CI fast
dvc init
dvc add data/raw/train.csv data/raw/later.csv
git add data/raw/*.dvc data/raw/.gitignore .dvc/config data/raw/holdout_features.csv
git add README.md src tests params.yaml pytest.ini requirements.txt reports .gitignore
git commit -m "Data checks, cleaning, DVC tracking, findings data part"
git push
```

Check the hash: `data/raw/train.csv.dvc` must show `md5: db60de059e97a2afeeb29580a6c9610d`.
If it shows something else, the CSV was changed. Copy it again from the zip.

Run it all (from the repo root):

```bash
PYTHONPATH=src python -m mp232.data_checks   # finds the 7 problems, fills findings.yaml
PYTHONPATH=src python -m mp232.cleaning      # writes the cleaned files
pytest -q                                    # 8 tests pass
```

On Windows PowerShell, use `$env:PYTHONPATH="src"` instead of `PYTHONPATH=src`.

## What the code found in train.csv (1000 rows)

| Problem | Present | Details | How the code finds it |
|---|---|---|---|
| leaking_column | yes | `units_billed_in_gst_return` | It is in train.csv but missing from holdout_features.csv, and its rank correlation with `units_sold` is above 0.95. GST returns are filed after the day is over, so we would not know the value when we predict. |
| unit_mixup | yes | `discount_pct`, `Old Town`, factor `0.01` | Mean per locality: Old Town is about 0.13, the others about 12.9. The ratio is about 0.01, an exact conversion: Old Town typed 0.12 (a fraction) instead of 12 (a percent). The form says "wrong = right x factor", so 12 x 0.01 = 0.12 gives 0.01. |
| sentinel_value | no | | Checks -1, -99, -999, 999, 9999 and similar. A sentinel must lie outside the range of the real readings. 99 appears in `flu_cases_reported`, but that column runs from 0 to 200, so 99 is a normal number, not a sentinel. |
| duplicate_rows | no | | `df.drop(columns="record_id").duplicated().sum()` is 0. We ignore `record_id`, because a copied row may get a new id. |
| stuck_sensor | yes | `temp_c`, 2026-03-19 to 2026-04-06 | Sorted by date, the longest run of one value is `temp_c = 38.0`, 117 rows over 19 days in a row. Real temperatures change every day. |
| target_typos | yes | 9 rows | Sort `units_sold`. Normal values go up to 618, then the next value is 1010 (a 1.6x jump), then values up to 4810. The 9 rows above the gap each match their GST units x 10. |
| spelling_variants | no | | `shop_type` and `locality` have exactly 3 clean spellings each, the same as in later.csv. |

So 4 of the 7 are present. The handbook says some are present and some are not.

## How the cleaning fixes each one (`cleaning.py`, steps 1 to 7)

1. **Leak:** drop `units_billed_in_gst_return`, from later.csv too.
2. **Duplicates:** none here. If there were any, we would keep the first copy.
3. **Spellings:** none here. If there were any, we would map them to the spellings in later.csv.
4. **Unit mixup:** divide Old Town's `discount_pct` by 0.01 (that is, multiply by 100). Afterwards all three localities average about 13%, and holdout Old Town is also about 13%, which confirms the fix.
5. **Sentinel:** none here. If there were one, it would become a blank (NaN).
6. **Stuck sensor:** drop the 117 rows dated 2026-03-19 to 2026-04-06. Their `temp_c` is fake. Filling them with one number (a median) would just create a new stuck run, and `temp_c` matters for the target (correlation about -0.2).
7. **Typos:** divide the 9 big targets by 10. For example, 2330 becomes 233, and its GST value is 227.
8. **Blanks (only from a sentinel, none here):** fill with the column median, so the model never sees NaN.

Result: 1000 rows become **883 rows**. Then `cleaning.py` re-runs all 7 checks on the cleaned data and stops with an error if any problem is left. It prints `self-check passed`.

## For the other members

- **Tanya (model):** train on `data/processed/train_clean.csv` (883 rows, the GST column already removed). Log `data_sha256` = `ec09369ac0905fcf2a5968864fae06906202ee67ace7a94429ca98fcc681e4e3`, the SHA-256 of the original train.csv.
- **Aaditya (drift):** compare PSI on the cleaned train against later.csv. `stock_lines` will clearly move: it is about 1600 in train and about 3000 in later.

## Viva questions you should be ready for

- *Why is the GST column a leak?* It is filled in after the sale, so it is not known when we predict. It is also missing from the holdout file.
- *Why is the factor 0.01 and not 100?* The form defines wrong = right x factor. Old Town's wrong value (0.12) = right value (12) x 0.01.
- *Why fix typos by dividing by 10 instead of dropping them?* We know the exact mistake (an extra zero), so we can recover the true value and keep the row.
- *Why is 99 not a sentinel?* It is inside the normal range of 0 to 200 flu cases, and it appears only 3 times.
- *Why drop the stuck rows instead of filling them?* A filled constant is still fake, and it would look stuck again. 883 rows are plenty for this model.
- *How do you know the cleaning worked?* `cleaning.py` re-runs every check on its own output and asserts that nothing is left.

## Cross-check done on 2026-11-28

Every finding was checked again by a separate script, directly on the raw file:

- **No blanks or non-numbers:** no cell is empty, and every numeric column parses as a number. No BOM, LF line endings, `train.csv` byte-identical to the zip.
- **Sentinel, absent:** no negative values anywhere, and no -1, -9, -99, -999, 999 or 9999 in any column. The most repeated values match a normal spread: `flu_cases_reported` 132 appears 13 times across 201 possible values.
- **Duplicates, absent:** 0 duplicates on the full row, without `record_id`, without `record_id` and `date`, and on the feature columns only. All record_ids are unique.
- **Spellings, absent:** each text column has exactly 3 exact strings, with no stray spaces or case changes, and they are the same as in later.csv and holdout.
- **Stuck sensor:** every row from 03-19 to 04-06 has `temp_c` = 38.0, and 38.0 appears nowhere else. 03-18 and 04-07 have varied values, so those dates are the exact edges of the run.
- **Typos:** the 9 rows' target / 10 matches their GST units within 6%. Normal rows go up to 618.
- **Unit factor:** Old Town `discount_pct` runs 0.00 to 0.25, the others 0 to 25. wrong = right x 0.01.
- **findings.yaml:** same keys as the template, `group_id` G261, booleans and numbers are real YAML types, and dates are YYYY-MM-DD strings. The template's comments are not kept (the tool reads only the values).
