import json
import logging

from fastapi.testclient import TestClient

import app.main as api


class FakeModel:
    def predict(self, dataframe):
        return [123.45]


client = TestClient(api.app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_good_prediction(monkeypatch):
    monkeypatch.setattr(api, "MODEL", FakeModel())

    payload = {
        "flu_cases_reported": 147,
        "temp_c": 10.2,
        "nearby_clinics": 12,
        "discount_pct": 5.3,
        "stock_lines": 1949,
        "distance_to_hospital_km": 1.86,
        "shop_type": "hospital_store",
        "locality": "New Town",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": 123.45}


def test_stock_lines_too_high():
    payload = {
        "flu_cases_reported": 147,
        "temp_c": 10.2,
        "nearby_clinics": 12,
        "discount_pct": 5.3,
        "stock_lines": 5501,
        "distance_to_hospital_km": 1.86,
        "shop_type": "hospital_store",
        "locality": "New Town",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_discount_negative():
    payload = {
        "flu_cases_reported": 147,
        "temp_c": 10.2,
        "nearby_clinics": 12,
        "discount_pct": -0.1,
        "stock_lines": 1949,
        "distance_to_hospital_km": 1.86,
        "shop_type": "hospital_store",
        "locality": "New Town",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_boundaries_accepted(monkeypatch):
    monkeypatch.setattr(api, "MODEL", FakeModel())

    payload = {
        "flu_cases_reported": 147,
        "temp_c": 10.2,
        "nearby_clinics": 12,
        "discount_pct": 0,
        "stock_lines": 5500,
        "distance_to_hospital_km": 1.86,
        "shop_type": "hospital_store",
        "locality": "New Town",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": 123.45}


def test_log_line_is_json():
    record = logging.LogRecord("mp232-api", logging.INFO, __file__, 1, "prediction", None, None)
    record.fields = {"prediction": 123.45}
    line = json.loads(api.JsonFormatter().format(record))
    assert line["event"] == "prediction" and line["prediction"] == 123.45 and "time" in line


def test_logger_writes_to_stdout_not_a_file():
    # ignore the handlers pytest itself attaches while it runs
    handlers = [h for h in api.logger.handlers if not type(h).__module__.startswith("_pytest")]
    assert not any(isinstance(h, logging.FileHandler) for h in handlers)   # never a file
    assert any(type(h) is logging.StreamHandler and isinstance(h.formatter, api.JsonFormatter)
               for h in handlers)
