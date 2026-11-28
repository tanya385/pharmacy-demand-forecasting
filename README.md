# MP232: Pharmacy Daily Sales (Guwahati)

SCSE3040 MLOps mini project.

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

## Run

```bash
pip install -r requirements.txt
# copy the CSVs from the original zip into data/raw/ (no DVC remote is set up)
PYTHONPATH=src python -m mp232.data_checks  # find the 7 data problems -> reports/findings.yaml
PYTHONPATH=src python -m mp232.cleaning     # write data/processed/*.csv
pytest -q
```
