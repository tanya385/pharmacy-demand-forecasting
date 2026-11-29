# Navya: 3 fixes before the deadline (commit from YOUR account)

Your API is merged, but three things would cost marks:

1. **`requirements.txt` pins fastapi twice** (0.115.6 and 0.115.12). pip refuses to install two
   different versions of one package, so CI cannot even install and goes red. Fixed: the 6 duplicate
   lines at the bottom are removed (the top list already has everything, plus mlflow).
2. **`/predict` required a 9th field, `date`.** The spec says exactly the 8 holdout feature columns.
   With `extra="forbid"`, a correct 8-field request got **422 "date missing"**, and your own
   `test_boundaries_accepted` fails for this reason. Fixed: `date` is removed from the request model
   and from the test payload (the model never uses the date).
3. **The Dockerfile never copied the model**, so the container would always answer 503.
   Fixed: `COPY models/ ./models/`. (Tanya commits `models/model.joblib` in step 5.)

## Commands (PowerShell, in the repo folder)

```powershell
git pull
# unzip mp232-navya-fix.zip into the repo folder, replace the 4 files when asked
git config user.email          # must print YOUR GitHub email
pytest -q tests/test_api.py    # 5 passed
git add app/main.py tests/test_api.py requirements.txt Dockerfile NAVYA_FIX.md
git commit -m "API: exactly 8 input fields, remove duplicate pins, copy model into image"
git push
```
Then check the **Actions** tab shows a green tick.
