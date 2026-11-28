# MP232: Pharmacy Daily Sales (Guwahati)

SCSE3040 MLOps mini project for pharmacy daily sales forecasting.

- **Group:** G261
- **Problem:** MP232
- **Faculty:** Yadit Kumar, Batch 6

| Enrolment no. | Name | Role |
|---|---|---|
| S24CSEU0551 | Snehil Jha | Data lead |
| S24CSEU0583 | Tanya Sinha | Model lead |
| S24CSEU0610 | Navya Loshali | Service lead |
| S24CSEU0616 | Aaditya Singh | Ops lead |

Predicts `units_sold` per shop per day (regression, MAE).

## What's in this repository

- `data/raw/`: the supplied `train.csv`, `later.csv`, and `holdout_features.csv` input datasets.
- `src/mp232/data_checks.py`: checks the training data for seven data-quality issues and updates the data section of `reports/findings.yaml`.
- `src/mp232/cleaning.py`: removes the target leak and repairs the detected data issues, then writes cleaned training and later datasets under `data/processed/`.
- `reports/findings.yaml`: records the findings for this dataset. Four of the seven checks detect an issue: a leaking feature, a discount unit mix-up, a stuck temperature sensor, and target typos.
- `tests/test_data_checks.py`: focused tests for the data checks.
- `params.yaml`: dataset paths and column configuration.
- `DATA_LEAD_GUIDE.md`: data investigation, cleaning rationale, and handoff notes.

Generated cleaned datasets and test/cache files are excluded from Git.

## Setup and run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m mp232.data_checks
PYTHONPATH=src python -m mp232.cleaning
pytest -q
```

On Windows PowerShell, set the source path before running the modules:

```powershell
$env:PYTHONPATH = "src"
python -m mp232.data_checks
python -m mp232.cleaning
pytest -q
```

Cleaning reduces the 1,000-row training dataset to 883 rows and verifies that the detected issues no longer remain. No model training or serving code is included in this data-lead submission.
