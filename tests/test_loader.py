import os
import pandas as pd
import pytest
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from data.loader import load_dataset

def test_load_dataset():
    # Test that datasets load correctly
    try:
        users = load_dataset("users.csv")
        assert isinstance(users, pd.DataFrame)
        assert not users.empty
    except FileNotFoundError:
        pytest.fail("users.csv could not be found.")
