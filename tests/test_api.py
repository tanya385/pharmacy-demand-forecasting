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
        "date": "2026-01-15",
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