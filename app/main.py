from contextlib import asynccontextmanager
from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str
    flu_cases_reported: int
    temp_c: float
    nearby_clinics: int
    discount_pct: float = Field(ge=0)
    stock_lines: int = Field(le=5500)
    distance_to_hospital_km: float
    shop_type: str
    locality: str


MODEL = None

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "model.joblib"
)


def load_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL

    try:
        MODEL = load_model()

        print(
            json.dumps({
                "event": "model_loaded",
                "status": "success" if MODEL is not None else "missing",
            }),
            flush=True,
        )

    except Exception as exc:
        MODEL = None

        print(
            json.dumps({
                "event": "model_loaded",
                "status": "failed",
                "error": str(exc),
            }),
            flush=True,
        )

    yield


app = FastAPI(
    title="MP232 Pharmacy Demand Prediction API",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):

    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="model not ready",
        )

    inputs = request.model_dump()

    input_df = pd.DataFrame([inputs])

    prediction = MODEL.predict(input_df)[0]

    if hasattr(prediction, "item"):
        prediction = prediction.item()

    log_entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs,
        "prediction": prediction,
    }

    print(json.dumps(log_entry), flush=True)

    return {"prediction": prediction}