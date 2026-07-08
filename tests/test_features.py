import os
import pandas as pd
import numpy as np
import pytest
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from features.builder import clean_data

def test_clean_data():
    # Setup mock data with outliers / negatives
    users = pd.DataFrame({
        "code": [0, 1],
        "company": [" 4You ", "Acme Factory"],
        "name": ["A", "B"],
        "gender": ["Male ", "female"],
        "age": [20, 30]
    })
    hotels = pd.DataFrame({
        "travelCode": [0],
        "userCode": [0],
        "name": ["Hotel A"],
        "place": ["Sao Paulo (SP)"],
        "days": [2],
        "price": [-50.0],  # Negative rate
        "total": [-100.0], # Negative total
        "date": ["2019-09-26"]
    })
    flights = pd.DataFrame({
        "travelCode": [0],
        "userCode": [0],
        "from": ["Recife (PE)"],
        "to": ["Florianopolis (SC)"],
        "flightType": ["economic"],
        "price": [-10.0],  # Negative rate
        "time": [2.5],
        "distance": [600.0],
        "agency": ["CloudFy"],
        "date": ["2019-09-26"]
    })
    
    # Run cleaning
    users_clean, hotels_clean, flights_clean = clean_data(users, hotels, flights)
    
    # Check negatives clipped at 0
    assert (hotels_clean["price"] >= 0).all()
    assert (hotels_clean["total"] >= 0).all()
    assert (flights_clean["price"] >= 0).all()
    assert hotels_clean.loc[0, "price"] == 0.0
    
    # Check categorical standardizations
    assert users_clean.loc[0, "gender"] == "male"
    assert users_clean.loc[0, "company"] == "4You"
