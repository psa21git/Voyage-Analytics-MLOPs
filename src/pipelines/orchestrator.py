import os
import sys

# Set paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import pipeline components
from data.loader import load_dataset
from features.builder import build_features
from models.train_flight_price import train_flight_model
from models.train_hotel_recommender import evaluate_recommender
from models.train_churn import train_churn_model
from pipelines.registry import register_and_promote_model

DATASETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "datasets"))


def run_ml_pipeline():
    print("=========================================")
    print("STARTING VOYAGE ANALYTICS MLOPS PIPELINE")
    print("=========================================\n")
    
    # 1. Ingestion
    print("--- [1/4] Ingestion ---")
    
    # 2. Feature store calculation
    print("\n--- [2/4] Feature Engineering & Feature Store ---")
    build_features()
    
    # 3. Model Development
    print("\n--- [3/4] Model Training & Tracking ---")
    
    print("Training Model 1: Flight Price Regressor...")
    flight_run_id, rmse, mape = train_flight_model()
    
    print("Training Model 2: Hotel Recommender...")
    hotel_run_id, prec_3, ndcg_3 = evaluate_recommender()
    
    print("Training Model 3: Churn Classifier...")
    churn_run_id, auc, f1 = train_churn_model()
    
    # 4. Model Registry Promotion
    print("\n--- [4/4] Model Registry Stage Promotion ---")
    
    flight_v, flight_stage = register_and_promote_model(
        model_name="flight_price_pipeline",
        run_id=flight_run_id,
        metric_name="RMSE",
        higher_is_better=False
    )
    print(f"Flight model version {flight_v} promoted to stage: {flight_stage}\n")
    
    hotel_v, hotel_stage = register_and_promote_model(
        model_name="hotel_recommender",
        run_id=hotel_run_id,
        metric_name="Precision_At_3",
        higher_is_better=True
    )
    print(f"Hotel model version {hotel_v} promoted to stage: {hotel_stage}\n")
    
    churn_v, churn_stage = register_and_promote_model(
        model_name="user_churn_pipeline",
        run_id=churn_run_id,
        metric_name="AUC",
        higher_is_better=True
    )
    print(f"Churn model version {churn_v} promoted to stage: {churn_stage}\n")
    
    print("\n=========================================")
    print("MLOPS ORCHESTRATION PIPELINE COMPLETED SUCCESSFULLY")
    print("=========================================")

if __name__ == "__main__":
    run_ml_pipeline()
