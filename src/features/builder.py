import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "datasets"))
STORE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "feature_store"))

os.makedirs(STORE_DIR, exist_ok=True)

def load_raw_data():
    """Loads raw datasets."""
    users = pd.read_csv(os.path.join(DATA_DIR, "users.csv"))
    hotels = pd.read_csv(os.path.join(DATA_DIR, "hotels.csv"))
    flights = pd.read_csv(os.path.join(DATA_DIR, "flights.csv"))
    
    # Cast dates
    flights["date"] = pd.to_datetime(flights["date"])
    hotels["date"] = pd.to_datetime(hotels["date"])
    
    return users, hotels, flights

def clean_data(users, hotels, flights):
    """Cleans and standardizes raw data."""
    # Check for negative prices or outliers and cap/correct them
    flights["price"] = flights["price"].clip(lower=0)
    hotels["price"] = hotels["price"].clip(lower=0)
    hotels["total"] = hotels["total"].clip(lower=0)
    
    # Standardize string categories
    users["gender"] = users["gender"].str.lower().str.strip()
    users["company"] = users["company"].str.strip()
    
    return users, hotels, flights

def build_features():
    """Calculates all features and saves them to the feature store."""
    print("Loading raw data...")
    users, hotels, flights = load_raw_data()
    
    print("Cleaning data...")
    users, hotels, flights = clean_data(users, hotels, flights)
    
    # ----------------------------------------------------
    # 1. HOTEL FEATURES
    # ----------------------------------------------------
    print("Building hotel features...")
    # price_rank: rank of hotels by price
    hotel_stats = hotels.groupby("name").agg(
        avg_price=("price", "mean"),
        total_bookings=("travelCode", "count"),
        place=("place", "first")
    ).reset_index()
    
    # Global price rank
    hotel_stats["price_rank"] = hotel_stats["avg_price"].rank(ascending=True, method="min").astype(int)
    
    # Occupancy rate: bookings / max simulated capacity (say, max bookings + 10%)
    max_capacity = hotel_stats["total_bookings"].max() * 1.1
    hotel_stats["occupancy_rate"] = (hotel_stats["total_bookings"] / max_capacity).round(4)
    
    hotels_features = hotel_stats[["name", "place", "avg_price", "price_rank", "occupancy_rate"]]
    
    # ----------------------------------------------------
    # 2. FLIGHT FEATURES
    # ----------------------------------------------------
    print("Building flight features...")
    # Route defined by from -> to
    flights["route"] = flights["from"] + "_" + flights["to"] + "_" + flights["flightType"]
    
    # Route level stats
    route_stats = flights.groupby("route").agg(
        avg_route_price=("price", "mean"),
        total_route_flights=("travelCode", "count")
    ).reset_index()
    
    # Merge back to calculate price_delta_avg
    flights = flights.merge(route_stats, on="route", how="left")
    flights["price_delta_avg"] = flights["price"] - flights["avg_route_price"]
    
    # Simulate days_to_departure (booking lead time) based on userCode & travelCode hash
    # To keep it reproducible and deterministic, we use travelCode & userCode modulo
    flights["days_to_departure"] = ((flights["travelCode"] * 7 + flights["userCode"] * 13) % 44) + 1
    
    # Save flight route characteristics
    flights_features = route_stats.copy()
    
    # ----------------------------------------------------
    # 3. USER FEATURES (Online & Historical)
    # ----------------------------------------------------
    print("Building user features...")
    
    # Join flights and hotels to compute user spend
    # Standard join on travelCode and userCode
    trips_merged = pd.merge(
        flights,
        hotels,
        on=["travelCode", "userCode"],
        suffixes=("_flight", "_hotel"),
        how="outer"
    )
    
    # Fill missing values
    trips_merged["price_flight"] = trips_merged["price_flight"].fillna(0)
    trips_merged["total"] = trips_merged["total"].fillna(0) # hotel spend
    trips_merged["trip_spend"] = trips_merged["price_flight"] + trips_merged["total"]
    
    # Ensure sorted by date of travel globally and index is unique
    trips_merged["date_trip"] = trips_merged["date_flight"].fillna(trips_merged["date_hotel"])
    trips_merged = trips_merged.sort_values(by="date_trip").reset_index(drop=True)
    # Re-sort by userCode and date_trip for final output
    trips_merged = trips_merged.sort_values(by=["userCode", "date_trip"]).reset_index(drop=True)
    
    # Most frequent destination (pref_destination)
    # For simplicity of computing running mode, we use the user's overall mode,
    # and for online we store it.
    user_dest_modes = trips_merged.groupby(["userCode", "to"])["travelCode"].count().reset_index()
    user_pref_dest = user_dest_modes.sort_values("travelCode", ascending=False).groupby("userCode").first().reset_index()
    user_pref_dest = user_pref_dest.rename(columns={"to": "pref_destination"})[["userCode", "pref_destination"]]
    
    # Online User Features (Latest state of user)
    max_date = trips_merged["date_trip"].max()
    year_ago = max_date - pd.Timedelta(days=365)
    
    user_latest_stats = trips_merged.groupby("userCode").agg(
        latest_avg_spend=("trip_spend", "mean"),
        latest_total_trips=("travelCode", "count")
    ).reset_index()
    
    # Trips last 12m from the end of dataset
    user_last_12m_count = trips_merged[trips_merged["date_trip"] >= year_ago].groupby("userCode")["travelCode"].count().rename("latest_trips_last_12m")
    
    users_features = users.merge(user_latest_stats, left_on="code", right_on="userCode", how="left")
    users_features = users_features.merge(user_last_12m_count, left_on="code", right_index=True, how="left")
    users_features = users_features.merge(user_pref_dest, left_on="code", right_on="userCode", how="left")
    # Clean up names
    users_features = users_features.rename(columns={
        "latest_avg_spend": "avg_spend",
        "latest_total_trips": "total_trips",
        "latest_trips_last_12m": "trips_last_12m"
    })
    users_features = users_features.drop(columns=["userCode"], errors="ignore")
    
    # Fill missing values: numeric with 0, pref_destination with 'unknown'
    numeric_cols = ["avg_spend", "total_trips", "trips_last_12m"]
    users_features[numeric_cols] = users_features[numeric_cols].fillna(0)
    users_features["pref_destination"] = users_features["pref_destination"].fillna("unknown")
    
    # ----------------------------------------------------
    # WRITE TO FEATURE STORE
    # ----------------------------------------------------
    print("Writing features to feature store...")
    users_features.to_parquet(os.path.join(STORE_DIR, "users_features.parquet"), index=False)
    hotels_features.to_parquet(os.path.join(STORE_DIR, "hotels_features.parquet"), index=False)
    flights_features.to_parquet(os.path.join(STORE_DIR, "flights_features.parquet"), index=False)
    
    # Also save training features (trips_merged with all rolling columns)
    trips_merged.to_parquet(os.path.join(STORE_DIR, "training_features.parquet"), index=False)
    
    print("Feature generation complete!")
    print(f"Users Features Saved: {users_features.shape}")
    print(f"Hotels Features Saved: {hotels_features.shape}")
    print(f"Flights Features Saved: {flights_features.shape}")
    print(f"Training Features Saved: {trips_merged.shape}")

if __name__ == "__main__":
    build_features()
