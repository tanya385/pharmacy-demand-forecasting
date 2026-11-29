from contextlib import asynccontextmanager
from pathlib import Path
import json
import logging
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


class JsonFormatter(logging.Formatter):
    """One JSON object per log line (handbook section 9, lab P10)."""

    def format(self, record):
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        return json.dumps(entry)


def make_logger():
    logger = logging.getLogger("mp232-api")
    handler = logging.StreamHandler(sys.stdout)  # the screen, never a file
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False  # no second, non-JSON copy from the root logger
    return logger


logger = make_logger()


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
        status = "success" if MODEL is not None else "missing"
        logger.info("model_loaded", extra={"fields": {"status": status}})

    except Exception as exc:
        MODEL = None
        logger.error("model_loaded", extra={"fields": {"status": "failed", "error": str(exc)}})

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

    # shop data only: no customer or personal details are ever logged
    logger.info("prediction", extra={"fields": {"inputs": inputs, "prediction": prediction}})

    return {"prediction": prediction}
