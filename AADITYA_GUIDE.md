# Ops lead part (Aaditya): what is here and how to use it

The longer explanation, with viva Q&A, is in `NAVYA_AADITYA_EXPLAINED.md` (Part 2).

## Files (new or changed)

| File | What it does | Handbook |
|---|---|---|
| `.github/workflows/ci.yml` | On every push (and PR): Python 3.12, `pip install -r requirements.txt`, `pytest -q`. | H, 8 pts |
| `k8s/deployment.yaml` | Deployment `mp232-api`, 2 replicas, image `mp232-api:1.0`, port 8000, readiness and liveness on `/health` (liveness waits 20 s vs 5 s). | I, 8 pts |
| `k8s/service.yaml` | Service `mp232-svc`, port 80 to targetPort 8000, selector `app: mp232-api`, the same as the pod label. | I |
| `src/mp232/monitoring.py` | PSI per numeric column, v1 MAE per locality, the v2 retrain, the 5% rule, MLflow registration of v2, and the `monitoring:` part of findings.yaml. | K, 8 pts |
| `tests/test_ops.py` | 9 tests: PSI, the 5% rule edges, the date split, MAE per group, a full `run()`, and checks that ci.yml and the k8s files match PROBLEM.md. No CSV, model or MLflow needed. | B |
| `params.yaml` | **Changed:** adds `model_path`, an `mlflow:` block (tracking uri, experiment and model names) and a `monitoring:` block (10 bins, 70%, 5%). | A |
| `requirements.txt` | **Changed:** adds `mlflow==3.15.2` (the handbook's MLflow version). Tanya needs it too. | A |

**JSON logging (section J)** is in Navya's `app/main.py`. I reviewed it against the handbook: it uses the `logging` module with a JSON formatter, writes one line per prediction to stdout and never to a file, and logs no personal data. Nothing needed changing.

## Step A: commit CI and k8s now (does not need Tanya)

```bash
git pull
# copy everything from mp232-aaditya.zip into the repo (say yes to replace params.yaml and requirements.txt)
# (if Tanya already pushed her params.yaml, keep hers: it already contains your mlflow and monitoring blocks)
pip install -r requirements.txt
pytest -q                     # expect: 25 passed
git add .github k8s src/mp232/monitoring.py tests/test_ops.py params.yaml requirements.txt AADITYA_GUIDE.md
git commit -m "Ops: CI workflow, Kubernetes files, monitoring and retrain code"
git push
```

Then open GitHub > **Actions** and wait for the **green tick**. The tool needs a green run before your form time.

## Step B: run monitoring, AFTER Tanya

Tanya must first:

1. use the names in `params.yaml` > `mlflow` (experiment and registered model `mp232-units-sold`, `sqlite:///mlflow.db`);
2. register v1 as **version 1** with the alias `champion`;
3. save the same model with `joblib.dump(model, "models/model.joblib")`. It must be a scikit-learn Pipeline on the 8 raw columns (see NAVYA_GUIDE.md).

Then:

```bash
git pull
PYTHONPATH=src python -m mp232.cleaning      # makes data/processed/ (not in git)
PYTHONPATH=src python -m mp232.monitoring
git add reports/findings.yaml mlflow.db models/model.joblib
git commit -m "Monitoring: PSI, MAE per locality, v2 retrain, promotion decision"
git push
```

What it does:

- `v2 = clone(v1)` gives the **same pipeline and settings**, untrained. It is fitted on train plus the oldest 70% of later.csv.
- v2 is always registered (as **version 2**), because the tool wants 2 or more versions.
- **Only if `mae_v2 <= 0.95 * mae_v1`** does it move `@champion` to version 2 and overwrite `models/model.joblib`, so the API serves v2.
- It refuses to run twice (it stops if the model already has 2 versions), so you cannot make a version 3 by accident.

**After this, Tanya writes `predictions/holdout_predictions.csv` with the final `@champion`.**

## Checked (29 Nov)

- 25 tests pass with the pinned versions (8 Snehil + 8 Navya + 9 new).
- **Full run on the real data, with a stand-in v1** (random forest, registered as version 1 @champion the way Tanya will):
  - PSI: `stock_lines` **3.76**, all the others below 0.08. So `most_drifted_feature: stock_lines`.
  - MAE per locality: Cantonment 72.0, New Town 81.0, **Old Town 206.3**, so the worst served is Old Town.
  - Check set: v1 116.8 vs v2 47.5, so **promote**.
  - With Tanya's real v1 (ridge, from train.py): Old Town 164.6 is the worst, and on the check set v1 70.2 vs v2 50.9 gives **promote**.
  - MLflow showed versions [1, 2], `@champion` pointing at 2, `data_sha256` on both runs, and findings.yaml with the data part kept.
  - A second run was refused, and the API loaded the new model.joblib fine.
- MAE numbers and the decision will change with Tanya's real model. **Always use the numbers the script writes.** PSI does not depend on the model.
- The CI and k8s files are checked by `tests/test_ops.py`. They have not been run on GitHub or a real cluster yet. The green tick is the real test.

## Viva in one breath

CI runs pytest on every push. The Deployment keeps 2 pods. The Service on port 80 finds them by the label `app: mp232-api` and forwards to 8000. Readiness decides traffic, and liveness restarts the container, so liveness waits longer. PSI compares 10 train-based bins: below 0.1 is stable and above 0.25 is big drift, and stock_lines is about 3.8. later.csv is sorted by date so we train on the past and check on the future. v2 is promoted only if it is at least 5% better, and it is registered either way.
