import os
import pandas as pd

STORE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "feature_store"))

def get_historical_features():
    """Retrieves the complete dataset of merged features with rolling columns for model training."""
    path = os.path.join(STORE_DIR, "training_features.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature table not found: {path}. Run builder.py first.")
    return pd.read_parquet(path)

def get_online_features(entity_type, entity_ids=None):
    """
    Retrieves the latest feature values for online serving.
    
    Parameters:
    - entity_type: One of 'users', 'hotels', 'flights'
    - entity_ids: List of primary keys (code for users, name for hotels, route for flights).
                  If None, returns all entities.
    """
    filename = f"{entity_type}_features.parquet"
    path = os.path.join(STORE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature table not found: {path}. Run builder.py first.")
        
    df = pd.read_parquet(path)
    
    if entity_ids is not None:
        if entity_type == "users":
            df = df[df["code"].isin(entity_ids)]
        elif entity_type == "hotels":
            df = df[df["name"].isin(entity_ids)]
        elif entity_type == "flights":
            df = df[df["route"].isin(entity_ids)]
            
    return df

if __name__ == "__main__":
    # Test retrieving features
    try:
        users = get_online_features("users", [0, 1, 2])
        print("Test retrieving online user features:")
        print(users)
    except Exception as e:
        print(f"Error (expected if builder has not run yet): {e}")
