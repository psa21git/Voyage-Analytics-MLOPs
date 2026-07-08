import os
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import mlflow
import sys

# Set paths
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
os.makedirs(MODELS_DIR, exist_ok=True)

# Import our feature store
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features.store import get_historical_features

class HotelCollaborativeRecommender:
    def __init__(self, k=3):
        self.k = k
        self.user_item_matrix = None
        self.user_similarity = None
        self.user_index_to_code = {}
        self.user_code_to_index = {}
        self.hotel_cols = []
        
    def fit(self, bookings_df):
        """Fits user-item matrix and similarity weights."""
        # Create user-hotel interaction counts
        interactions = bookings_df.groupby(["userCode", "name"])["travelCode"].count().reset_index()
        interactions = interactions.rename(columns={"travelCode": "rating"})
        
        # Pivot
        self.user_item_matrix = interactions.pivot(
            index="userCode", columns="name", values="rating"
        ).fillna(0)
        
        self.hotel_cols = list(self.user_item_matrix.columns)
        
        # Mappings
        self.user_index_to_code = {i: code for i, code in enumerate(self.user_item_matrix.index)}
        self.user_code_to_index = {code: i for i, code in enumerate(self.user_item_matrix.index)}
        
        # User Cosine Similarity
        self.user_similarity = cosine_similarity(self.user_item_matrix.values)
        
    def recommend(self, user_code, top_n=3):
        """Recommends top_n hotels for a user."""
        if user_code not in self.user_code_to_index:
            # Cold start: recommend most popular hotels
            return self.hotel_cols[:top_n]
            
        user_idx = self.user_code_to_index[user_code]
        
        # Weighted rating based on similarity
        similarity_scores = self.user_similarity[user_idx]
        user_ratings = self.user_item_matrix.values
        
        # Calculate predicted scores
        pred_scores = np.dot(similarity_scores, user_ratings) / (np.sum(np.abs(similarity_scores)) + 1e-9)
        
        # Mask already visited hotels (optional, but standard)
        visited = self.user_item_matrix.iloc[user_idx] > 0
        pred_scores[visited] = -1.0 # set visited hotels score to low
        
        # Sort and rank
        top_indices = np.argsort(pred_scores)[::-1][:top_n]
        return [self.hotel_cols[i] for i in top_indices]

def evaluate_recommender():
    print("Loading bookings data...")
    df = get_historical_features()
    
    # Filter transaction rows with hotel bookings
    df_hotel = df[df["name"].notnull()].copy()
    print(f"Hotel bookings shape: {df_hotel.shape}")
    
    # Validation split: hold out last hotel booking of users with multiple bookings
    user_counts = df_hotel["userCode"].value_counts()
    eval_users = user_counts[user_counts >= 2].index
    
    # Mask last booking for evaluation users
    df_hotel = df_hotel.sort_values(by="date_trip")
    df_hotel["rank_rev"] = df_hotel.groupby("userCode").cumcount(ascending=False)
    
    train_mask = (df_hotel["rank_rev"] > 0) | (~df_hotel["userCode"].isin(eval_users))
    train_df = df_hotel[train_mask]
    test_df = df_hotel[~train_mask]
    
    recommender = HotelCollaborativeRecommender()
    print("Fitting collaborative filtering recommender...")
    recommender.fit(train_df)
    
    # Evaluate Precision@3 and NDCG@3 on test set
    hits = 0
    ndcg_sum = 0
    total = len(test_df)
    
    print(f"Evaluating on {total} test users...")
    for idx, row in test_df.iterrows():
        user = row["userCode"]
        actual_hotel = row["name"]
        
        recs = recommender.recommend(user, top_n=3)
        
        if actual_hotel in recs:
            hits += 1
            rank = recs.index(actual_hotel) + 1
            ndcg_sum += 1.0 / np.log2(rank + 1)
            
    precision_at_3 = hits / total
    ndcg_at_3 = ndcg_sum / total
    
    print(f"Metrics: Precision@3 = {precision_at_3:.4f}, NDCG@3 = {ndcg_at_3:.4f}")
    
    # Log to MLflow
    mlflow.set_experiment("Hotel_Recommendation")
    with mlflow.start_run() as run:
        mlflow.log_metric("Precision_At_3", precision_at_3)
        mlflow.log_metric("NDCG_At_3", ndcg_at_3)
        
        # Save model
        model_path = os.path.join(MODELS_DIR, "hotel_recommender.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(recommender, f)
        
        # Log model to MLflow
        mlflow.sklearn.log_model(recommender, "hotel_recommender", serialization_format="pickle")
        
        print(f"Model saved locally to {model_path}")
        print(f"MLflow Run ID: {run.info.run_id}")
        return run.info.run_id, precision_at_3, ndcg_at_3

if __name__ == "__main__":
    evaluate_recommender()
