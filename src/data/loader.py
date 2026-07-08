import os
import pandas as pd
import numpy as np

DATASETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "datasets"))

def load_dataset(filename):
    """Loads a CSV dataset from the datasets directory."""
    path = os.path.join(DATASETS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    print(f"Loading {filename}...")
    return pd.read_csv(path)
