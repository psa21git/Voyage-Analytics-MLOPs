import os
import sys
import pickle
import time
import json
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from pydantic import ValidationError

# Set paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from api.schemas import FlightPriceRequest, HotelRecommendRequest, ChurnScoreRequest
from features.store import get_online_features

app = Flask(__name__, static_folder="static", static_url_path="")

# TTL Cache for recommendations (1 hour = 3600 seconds)
class SimpleTTLCache:
    def __init__(self, ttl_seconds=3600):
        self.ttl = ttl_seconds
        self.cache = {}
        
    def get(self, key):
        if key in self.cache:
            val, expire_time = self.cache[key]
            if time.time() < expire_time:
                return val
            else:
                del self.cache[key]
        return None
        
    def set(self, key, val):
        self.cache[key] = (val, time.time() + self.ttl)

recommendation_cache = SimpleTTLCache(ttl_seconds=3600)

# Paths to models
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
FLIGHT_MODEL_PATH = os.path.join(MODELS_DIR, "flight_price_pipeline.pkl")
HOTEL_MODEL_PATH = os.path.join(MODELS_DIR, "hotel_recommender.pkl")
CHURN_MODEL_PATH = os.path.join(MODELS_DIR, "user_churn_pipeline.pkl")

# Load models on startup
print("Loading model binaries on startup...")
try:
    with open(FLIGHT_MODEL_PATH, "rb") as f:
        flight_model = pickle.load(f)
    with open(HOTEL_MODEL_PATH, "rb") as f:
        hotel_model = pickle.load(f)
    with open(CHURN_MODEL_PATH, "rb") as f:
        churn_model = pickle.load(f)
    print("All models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    flight_model, hotel_model, churn_model = None, None, None

@app.route("/", methods=["GET"])
def home():
    return app.send_static_file("index.html")



@app.route("/features/user/<int:user_id>", methods=["GET"])
def get_user_features(user_id):
    try:
        features = get_online_features("users", [user_id])
        if features.empty:
            return jsonify({"error": f"User ID {user_id} not found"}), 404
        # Convert row values to native Python types
        row_dict = features.iloc[0].to_dict()
        # Clean any float/int values for json serialization
        for k, v in row_dict.items():
            if pd.isna(v):
                row_dict[k] = None
            elif isinstance(v, (np.integer, int)):
                row_dict[k] = int(v)
            elif isinstance(v, (np.floating, float)):
                row_dict[k] = float(v)
        return jsonify(row_dict)
    except Exception as e:
        return jsonify({"error": f"Failed to retrieve user features: {e}"}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "timestamp": time.time()})

@app.route("/predict/flight-price", methods=["POST"])
def predict_flight_price():
    if not flight_model:
        return jsonify({"error": "Flight model is not loaded"}), 500
        
    try:
        data = request.get_json() or {}
        payload = FlightPriceRequest(**data)
    except ValidationError as err:
        return jsonify({"error": err.errors()}), 400
        
    # Construct input dataframe matching trained columns
    input_df = pd.DataFrame([{
        "from": payload.origin,
        "to": payload.destination,
        "flightType": payload.flightType,
        "agency": payload.agency,
        "distance": payload.distance,
        "days_to_departure": payload.days_to_departure
    }])
    
    try:
        prediction = flight_model.predict(input_df)[0]
        return jsonify({
            "origin": payload.origin,
            "destination": payload.destination,
            "predicted_price": float(prediction)
        })
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {e}"}), 500

@app.route("/recommend/hotels", methods=["POST"])
def recommend_hotels():
    if not hotel_model:
        return jsonify({"error": "Hotel recommender is not loaded"}), 500
        
    try:
        data = request.get_json() or {}
        payload = HotelRecommendRequest(**data)
    except ValidationError as err:
        return jsonify({"error": err.errors()}), 400
        
    # Check cache
    cached_recs = recommendation_cache.get(payload.user_id)
    if cached_recs is not None:
        return jsonify({
            "user_id": payload.user_id,
            "recommended_hotels": cached_recs,
            "cached": True
        })
        
    try:
        recs = hotel_model.recommend(payload.user_id, top_n=3)
        recommendation_cache.set(payload.user_id, recs)
        return jsonify({
            "user_id": payload.user_id,
            "recommended_hotels": recs,
            "cached": False
        })
    except Exception as e:
        return jsonify({"error": f"Recommendation failed: {e}"}), 500

@app.route("/score/churn", methods=["POST"])
def score_churn():
    if not churn_model:
        return jsonify({"error": "Churn classifier is not loaded"}), 500
        
    try:
        data = request.get_json() or {}
        payload = ChurnScoreRequest(**data)
    except ValidationError as err:
        return jsonify({"error": err.errors()}), 400
        
    # Query online feature store for user historical state
    try:
        user_features = get_online_features("users", [payload.user_id])
    except Exception as e:
        return jsonify({"error": f"Failed to retrieve features: {e}"}), 500
        
    if user_features.empty:
        return jsonify({"error": f"User ID {payload.user_id} not found in feature store"}), 404
        
    user_row = user_features.iloc[0]
    
    # Merge payload features with online features
    input_df = pd.DataFrame([{
        "age": int(user_row["age"]),
        "gender": str(user_row["gender"]),
        "company": str(user_row["company"]),
        "avg_spend": float(user_row["avg_spend"]),
        "total_trips": int(user_row["total_trips"]),
        "trips_last_12m": int(user_row["trips_last_12m"]),
        "price_flight": payload.price_flight,
        "total": payload.total,
        "days": payload.days
    }])
    
    try:
        churn_prob = churn_model.predict_proba(input_df)[0][1]
        will_churn = int(churn_model.predict(input_df)[0])
        return jsonify({
            "user_id": payload.user_id,
            "churn_probability": float(churn_prob),
            "will_churn_hotel": will_churn
        })
    except Exception as e:
        return jsonify({"error": f"Scoring failed: {e}"}), 500

if __name__ == "__main__":
    # Run server locally on port 5000
    app.run(host="0.0.0.0", port=5000, debug=False)
