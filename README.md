# MP232: Pharmacy Daily Sales Forecasting

SCSE3040 MLOps mini project for predicting daily pharmacy sales in Guwahati.

| Project detail | Value |
|---|---|
| Group | G261 |
| Problem | MP232 |
| Faculty | Yadit Kumar, Batch 6 |
| Target | `units_sold` per shop per day |
| Task | Regression; model evaluation metric is MAE |

## Team

| Enrolment no. | Name | Role |
|---|---|---|
| S24CSEU0551 | Snehil Jha | Data lead |
| S24CSEU0583 | Tanya Sinha | Model lead |
| S24CSEU0610 | Navya Loshali | Service lead |
| S24CSEU0616 | Aaditya Singh | Ops lead |

## Work completed so far

### Data checks and cleaning

The data-preparation code and findings are implemented:

- Added checks for seven data-quality issues: target leakage, unit mix-ups, sentinel values, duplicate rows, stuck sensors, target typos, and spelling variants.
- Recorded the findings in `reports/findings.yaml`. Four issues were found in the training data:
  - `units_billed_in_gst_return` is a leaking column and is removed.
  - `discount_pct` values for `Old Town` use a fraction instead of a percentage and are corrected.
  - `temp_c` is stuck at 38.0 from 2026-03-19 through 2026-04-06; those 117 rows are removed.
  - Nine `units_sold` values have an extra zero and are divided by 10.
- Confirmed that sentinel values, duplicate rows, and spelling variants were not found.
- Added a cleaning self-check that reruns the data checks and fails if an issue remains.
- Added eight focused pytest tests using small generated dataframes, so the tests do not require the project CSVs.
- Added `params.yaml` for data paths and column settings, and DVC pointer files for the training and later datasets.

The data-lead notes in [`DATA_LEAD_GUIDE.md`](DATA_LEAD_GUIDE.md) document the investigation and cleaning decisions.

### Current project status

The data validation and cleaning part is implemented. Model training and evaluation, service/API implementation, and operations/drift monitoring have not yet been filled in. The corresponding experiment and monitoring fields in `reports/findings.yaml` are still placeholders.

## Repository layout

```text
data/
  raw/                   # Holdout features and DVC pointers for train/later CSVs
reports/
  findings.yaml          # Data-quality findings and remaining project fields
src/mp232/
  data_checks.py         # Seven data-quality checks
  cleaning.py            # Data-cleaning pipeline and self-check
tests/
  test_data_checks.py    # Focused data-check and cleaning tests
params.yaml              # Dataset paths and column configuration
```

## Set up and run

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The raw `train.csv` and `later.csv` files are not included in this repository; they are represented by DVC pointer files. No DVC remote is configured yet, so place those files in `data/raw/` from the supplied project data before running the pipeline. `data/raw/holdout_features.csv` is already included.

From the repository root, run:

```bash
python -m mp232.data_checks
python -m mp232.cleaning
pytest -q
```

The package lives under `src/`. If it is not installed into the active Python environment, set `PYTHONPATH` before running the commands:

**macOS/Linux**

```bash
export PYTHONPATH=src
```

**Windows PowerShell**

```powershell
$env:PYTHONPATH = "src"
```

The data-check command prints and writes the `data_issues` section in `reports/findings.yaml`. The cleaning command writes `data/processed/train_clean.csv` and `data/processed/later_clean.csv`; these generated files are git-ignored.
