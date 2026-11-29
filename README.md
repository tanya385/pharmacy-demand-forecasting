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

## Status: complete

Every stage of the pipeline is in this repository: versioned data, the seven data checks and cleaning, MLflow tracking and registry, the FastAPI service, Docker, CI, Kubernetes, drift monitoring with a retrain, and the holdout predictions.

## Results

### Data problems found in `train.csv`

| Problem | Present | Details |
|---|---|---|
| Leaking column | yes | `units_billed_in_gst_return` (filled in after the sale, missing from the holdout), dropped |
| Unit mix-up | yes | `discount_pct` in `Old Town` stored as a fraction (factor 0.01), converted back to percent |
| Sentinel value | no | |
| Duplicate rows | no | |
| Stuck sensor | yes | `temp_c` stuck at 38.0 from 2026-03-19 to 2026-04-06 (117 rows), rows dropped |
| Target typos | yes | 9 `units_sold` values with an extra zero, divided by 10 |
| Spelling variants | no | |

A self-check reruns all seven checks on the cleaned data and fails if any problem is left.

### Model (MLflow, `sqlite:///mlflow.db`)

- 4 candidate runs in experiment `mp232-units-sold`, each logging `data_sha256` and a validation `mae` (newest 20% of the cleaned train, by date).
- v1 = linear regression (validation MAE 19.85), registered as version 1 of `mp232-units-sold`.

### Monitoring and retraining (`later.csv`)

| Check | Result |
|---|---|
| Most drifted column (PSI, 10 bins) | `stock_lines`, PSI 3.76 (all other columns below 0.08) |
| Worst served locality (v1 MAE) | Old Town, 164.4 (Cantonment 32.9, New Town 33.3) |
| v1 vs v2 on the newest 30% of `later.csv` | 70.07 vs 50.81 |
| Decision (promote only if at least 5% better) | **promote**: v2 is version 2 and `@champion` |

`predictions/holdout_predictions.csv` has all 250 holdout rows, predicted by the champion (v2).

## Repository layout

```text
app/main.py              FastAPI service: GET /health, POST /predict, JSON logs to stdout
src/mp232/
  data_checks.py         the seven data-quality checks
  cleaning.py            cleaning and the self-check
  train.py               4 MLflow runs, registers v1 @champion, saves models/model.joblib
  monitoring.py          PSI, MAE per locality, v2 retrain, the 5% promotion rule
  predict.py             holdout predictions with the champion
tests/                   pytest on small generated data (no CSVs, no model needed)
data/raw/                train.csv.dvc and later.csv.dvc (DVC pointers), holdout_features.csv
models/model.joblib      the champion pipeline the API serves
mlflow.db                MLflow tracking and model registry
reports/findings.yaml    the filled-in findings form
predictions/             holdout_predictions.csv
Dockerfile, .dockerignore
.github/workflows/ci.yml runs pytest on every push
k8s/                     Deployment mp232-api (2 replicas) and Service mp232-svc (80 -> 8000)
params.yaml              paths, column lists, MLflow names, monitoring settings
```

## Run the pipeline

```bash
python -m pip install -r requirements.txt
```

The raw `train.csv` and `later.csv` are not in git (only their DVC pointers). Copy them from the project zip into `data/raw/` first. Never open them in Excel: that changes their hash.

From the repository root, with `PYTHONPATH` set to `src` (`export PYTHONPATH=src` on macOS/Linux, `$env:PYTHONPATH = "src"` in Windows PowerShell):

```bash
python -m mp232.data_checks     # the seven checks
python -m mp232.cleaning        # writes data/processed/ (git-ignored)
python -m mp232.train           # v1, once
python -m mp232.monitoring      # PSI, MAE per group, v2, once
python -m mp232.predict         # predictions/holdout_predictions.csv
pytest -q
```

Run the API locally: `uvicorn app.main:app --port 8000`, or build the image with `docker build -t mp232-api:1.0 .`
