"""
Test EDA and Stacking endpoints
"""
import sys
import json
import pandas as pd
import numpy as np
from app import app, dataset, X_train, X_test, y_train, y_test

# Load dataset
print("Loading dataset...")
dataset = pd.read_csv('../../insider_threat_dataset.csv')
print(f"Dataset loaded: {dataset.shape}")

# Test EDA
print("\n=== Testing EDA ===")
with app.test_client() as client:
    # First set the global dataset
    import app as app_module
    app_module.dataset = dataset
    
    response = client.get('/api/eda')
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.get_json()
        print(f"Success: {data.get('success')}")
        if data.get('success'):
            stats = data['stats']
            print(f"Shape: {stats['shape']}")
            print(f"Missing values: {sum(stats['missing_values'].values())}")
            print(f"Columns: {len(stats['columns'])}")
            print("✓ EDA working!")
        else:
            print(f"Error: {data.get('error')}")
    else:
        print(f"Error response: {response.get_json()}")
