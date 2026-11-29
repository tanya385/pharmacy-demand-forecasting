# Tanya (model lead): steps 5 and 7

What this zip adds to the repo:

| File | What it does |
|---|---|
| `src/mp232/train.py` | 4 MLflow runs (linear regression, ridge, random forest, gradient boosting), each logging `data_sha256` and `mae`. Registers the best as **version 1 @champion** of `mp232-units-sold` in `sqlite:///mlflow.db`, saves `models/model.joblib`, fills `tracking:` in findings.yaml |
| `src/mp232/predict.py` | Writes `predictions/holdout_predictions.csv` (`record_id`, `prediction`, 250 rows) with the **final** champion |
| `tests/test_model.py` | 5 tests on made-up data (no CSV, no MLflow), so CI stays green |

Unzip so the files land in those exact paths inside the repo folder.

---

## STEP 5: train and register (do this NOW, from your own GitHub account)

```powershell
cd $HOME\pharmacy-demand-forecasting
git pull
git config user.email          # must print YOUR GitHub email (tanyasnh724@gmail.com)

# the raw CSVs are not in git (DVC); copy them from the course zip
Copy-Item "$HOME\Downloads\G261_MP232\data\train.csv", "$HOME\Downloads\G261_MP232\data\later.csv" data\raw\

.venv\Scripts\Activate.ps1     # or: py -3.12 -m venv .venv  first, if there is no .venv yet
pip install -r requirements.txt

$env:PYTHONPATH = "src"
python -m mp232.cleaning       # makes data/processed/ (git-ignored)
python -m mp232.train          # 4 runs, prints each MAE, registers v1 @champion
pytest -q                      # everything must pass
```

**Check the output:** 4 lines of `validation MAE`, then `registered 'mp232-units-sold' version 1 @champion`.
Open `reports\findings.yaml`: the `tracking:` part now has no nulls and `champion_version: 1`.

```powershell
git status                     # must NOT list train.csv or later.csv
git add src/mp232/train.py src/mp232/predict.py tests/test_model.py TANYA_GUIDE.md mlflow.db models/model.joblib reports/findings.yaml
git commit -m "Model: 4 MLflow runs, champion v1, model.joblib, predict script"
git push
```

**`mlflow.db` must be in this push.** Aaditya's monitoring reads v1 from it. Then tell Aaditya to do his step 6.

> If train says "already registered": v1 already exists, so don't run it again. If you truly must restart, delete `mlflow.db` and `models\model.joblib` first.

---

## STEP 7: holdout predictions (ONLY after Aaditya has pushed step 6)

```powershell
cd $HOME\pharmacy-demand-forecasting
git pull                       # brings Aaditya's v2 model.joblib, mlflow.db, findings.yaml
$env:PYTHONPATH = "src"
python -m mp232.predict
```
**Check:** it prints `champion version 2: wrote 250 predictions`. (If it says version 1, you did not pull Aaditya's push yet.)

```powershell
git add predictions/holdout_predictions.csv
git commit -m "Holdout predictions with final champion"
git push
```

---

## What to say at the viva

- **Why a Pipeline?** The API gets raw values. Scaling and one-hot encoding live inside the pipeline, so the same steps run in training, in monitoring's `clone()` for v2, and in serving. Nothing can drift apart.
- **Why split by date (80/20)?** We predict the future, so we validate on the newest days. A random split would let the model peek at days around the ones it is tested on.
- **Why refit on all the train after choosing?** The split is only for *choosing* a model. The champion should learn from every cleaned row.
- **What is `data_sha256`?** The fingerprint of the raw train.csv on every run, so anyone can prove which data a model was trained on.
- **Why does predict load `model.joblib`, not MLflow?** `mlruns/` (the artifact folder) is git-ignored, but `model.joblib` is committed. monitoring.py overwrites it with v2 when v2 is promoted, so it is always the current champion.
- **`handle_unknown="ignore"`:** a category never seen in training becomes all zeros instead of crashing the API.
