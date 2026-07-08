import os
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score
import mlflow
import mlflow.sklearn
import sys

# Set paths
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
os.makedirs(MODELS_DIR, exist_ok=True)

# Import our feature store
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features.store import get_historical_features

def train_churn_model():
    print("Loading training features from feature store...")
    df = get_historical_features().copy()
    
    # Sort and parse date
    df["date_trip"] = pd.to_datetime(df["date_trip"])
    df = df.sort_values(by=["userCode", "date_trip"]).reset_index(drop=True)
    
    # Target definition: Churn from booking a hotel on the next trip.
    df["has_hotel"] = df["name"].notnull().astype(int)
    df["next_trip_has_hotel"] = df.groupby("userCode")["has_hotel"].shift(-1)
    
    # will_churn_hotel = 1 if the next trip has no hotel (has_hotel = 0), else 0
    df["will_churn_hotel"] = (df["next_trip_has_hotel"] == 0).astype(int)
    
    # Drop the last transaction of each user since we cannot observe subsequent behavior
    df = df[df["next_trip_has_hotel"].notnull()].copy()
    
    # Load and merge user features (age, gender, company, avg_spend, total_trips, trips_last_12m)
    users_features_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "feature_store", "users_features.parquet"))
    users = pd.read_parquet(users_features_path)
    df = df.merge(users, left_on="userCode", right_on="code", how="left")
    print(f"Dataset size after labeling: {df.shape}")
    
    # Features and Target
    features = [
        "age", "gender", "company",
        "avg_spend", "total_trips", "trips_last_12m",
        "price_flight", "total", "days"
    ]
    target = "will_churn_hotel"
    
    X = df[features]
    y = df[target]
    
    # Chronological Split (Train: before 2022-07-01, Test: on or after 2022-07-01)
    split_date = pd.to_datetime("2022-07-01")
    train_mask = df["date_trip"] < split_date
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[~train_mask]
    y_test = y[~train_mask]
    
    print(f"Train size: {X_train.shape[0]} samples, Test size: {X_test.shape[0]} samples")
    
    # Define preprocessing
    categorical_cols = ["gender", "company"]
    numeric_cols = ["age", "avg_spend", "total_trips", "trips_last_12m", "price_flight", "total", "days"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
            ("num", StandardScaler(), numeric_cols)
        ]
    )
    
    # Model parameters
    params = {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "scale_pos_weight": len(y_train[y_train == 0]) / len(y_train[y_train == 1]), # handle imbalance
        "random_state": 42
    }
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", xgb.XGBClassifier(**params))
    ])
    
    # Start MLflow run
    mlflow.set_experiment("User_Churn_Prediction")
    with mlflow.start_run() as run:
        print("Training XGBoost Classifier...")
        pipeline.fit(X_train, y_train)
        
        # Predictions & Evaluation
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        print(f"Metrics: AUC={auc:.4f}, F1={f1:.4f}, Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
        
        # Log to MLflow
        mlflow.log_params(params)
        mlflow.log_metric("AUC", auc)
        mlflow.log_metric("F1", f1)
        mlflow.log_metric("Accuracy", accuracy)
        mlflow.log_metric("Precision", precision)
        mlflow.log_metric("Recall", recall)
        
        # Log model
        mlflow.sklearn.log_model(pipeline, "user_churn_pipeline", serialization_format="pickle")
        
        # Save model locally
        model_path = os.path.join(MODELS_DIR, "user_churn_pipeline.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)
            
        print(f"Model saved locally to {model_path}")
        print(f"MLflow Run ID: {run.info.run_id}")
        return run.info.run_id, auc, f1

if __name__ == "__main__":
    train_churn_model()
