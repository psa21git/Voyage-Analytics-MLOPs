import os
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import mlflow
import mlflow.sklearn

# Set paths
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
os.makedirs(MODELS_DIR, exist_ok=True)

# Import our feature store
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features.store import get_historical_features

def train_flight_model():
    print("Loading training features from feature store...")
    df = get_historical_features()
    
    # Filter rows where a flight booking exists
    df_flight = df[df["price_flight"] > 0].copy()
    print(f"Flight dataset shape: {df_flight.shape}")
    
    # Features & Target
    features = ["from", "to", "flightType", "agency", "distance", "days_to_departure"]
    target = "price_flight"
    
    X = df_flight[features]
    y = df_flight[target]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define preprocessing
    categorical_cols = ["from", "to", "flightType", "agency"]
    numeric_cols = ["distance", "days_to_departure"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
            ("num", StandardScaler(), numeric_cols)
        ]
    )
    
    # Hyperparameters
    params = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42
    }
    
    # Pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", xgb.XGBRegressor(**params))
    ])
    
    # Start MLflow Run
    mlflow.set_experiment("Flight_Price_Prediction")
    with mlflow.start_run() as run:
        print("Training XGBoost Regressor model...")
        pipeline.fit(X_train, y_train)
        
        # Predictions & Evaluation
        y_pred = pipeline.predict(X_test)
        
        rmse = root_mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        
        print(f"Metrics: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape*100:.2f}%")
        
        # Log params & metrics
        mlflow.log_params(params)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("MAPE", mape)
        
        # Log model
        mlflow.sklearn.log_model(pipeline, "flight_price_pipeline", serialization_format="pickle")
        
        # Save locally
        model_path = os.path.join(MODELS_DIR, "flight_price_pipeline.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)
            
        print(f"Model saved locally to {model_path}")
        print(f"MLflow Run ID: {run.info.run_id}")
        return run.info.run_id, rmse, mape

if __name__ == "__main__":
    train_flight_model()
