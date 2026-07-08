import os
import json
import pytest
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from api.app import app

@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data["status"] == "healthy"

def test_predict_flight_price(client):
    payload = {
        "origin": "Recife (PE)",
        "destination": "Florianopolis (SC)",
        "flightType": "economic",
        "agency": "CloudFy",
        "distance": 676.53,
        "days_to_departure": 15
    }
    response = client.post("/predict/flight-price", json=payload)
    assert response.status_code == 200
    data = json.loads(response.data)
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
    assert data["predicted_price"] > 0

def test_predict_flight_price_invalid(client):
    payload = {
        "origin": "Recife (PE)",
        "distance": -10.0, # Invalid negative distance
        "days_to_departure": 50 # Out of bounds
    }
    response = client.post("/predict/flight-price", json=payload)
    assert response.status_code == 400 # Validation error

def test_recommend_hotels_and_caching(client):
    payload = {"user_id": 0}
    
    # First call: not cached
    response1 = client.post("/recommend/hotels", json=payload)
    assert response1.status_code == 200
    data1 = json.loads(response1.data)
    assert "recommended_hotels" in data1
    assert data1["cached"] is False
    
    # Second call: cached
    response2 = client.post("/recommend/hotels", json=payload)
    assert response2.status_code == 200
    data2 = json.loads(response2.data)
    assert data2["cached"] is True
    assert data2["recommended_hotels"] == data1["recommended_hotels"]

def test_score_churn(client):
    payload = {
        "user_id": 0,
        "price_flight": 150.0,
        "total": 600.0,
        "days": 3
    }
    response = client.post("/score/churn", json=payload)
    assert response.status_code == 200
    data = json.loads(response.data)
    assert "churn_probability" in data
    assert "will_churn_hotel" in data
    assert 0.0 <= data["churn_probability"] <= 1.0
