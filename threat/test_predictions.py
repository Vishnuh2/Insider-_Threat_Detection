#!/usr/bin/env python
"""
Test script for predictions function
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import RidgeClassifier
import joblib
import os

print("\n" + "="*60)
print("TESTING PREDICTION FUNCTIONALITY")
print("="*60)

# Load dataset
print("\n1. Loading and preprocessing dataset...")
try:
    dataset = pd.read_csv('insider_threat_dataset.csv')
    print(f"   ✓ Dataset: {dataset.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Preprocess
print("\n2. Preprocessing...")
try:
    data = dataset.copy()
    
    # Handle missing values
    num_cols = data.select_dtypes(include=['number']).columns
    data[num_cols] = data[num_cols].fillna(data[num_cols].mean())
    
    cat_cols = data.select_dtypes(exclude=['number']).columns
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        label_encoders[col] = le
    
    # Split
    y = data['is_malicious']
    X = data.drop(columns=['is_malicious'])
    
    print(f"   ✓ Features: {X.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Train-test split
print("\n3. Train-test split...")
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   ✓ Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Train model
print("\n4. Training Ridge model...")
try:
    model = RidgeClassifier()
    model.fit(X_train, y_train)
    print(f"   ✓ Model trained")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Save test data
print("\n5. Creating test data file...")
try:
    test_sample = X_test.head(100).copy()
    test_file = 'test_predictions.csv'
    test_sample.to_csv(test_file, index=False)
    print(f"   ✓ Test file created: {test_file}")
    print(f"     Columns: {test_sample.columns.tolist()}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Test predictions
print("\n6. Testing predictions on new data...")
try:
    print(f"   Loading test data: {test_file}")
    pred_data = pd.read_csv(test_file)
    print(f"   ✓ Loaded: {pred_data.shape}")
    
    print(f"   Checking columns...")
    required_cols = X.columns.tolist()
    missing = set(required_cols) - set(pred_data.columns)
    if missing:
        print(f"   ✗ Missing columns: {missing}")
    else:
        print(f"   ✓ All required columns present")
    
    print(f"   Handling missing values...")
    num_cols = pred_data.select_dtypes(include=['number']).columns
    pred_data[num_cols] = pred_data[num_cols].fillna(pred_data[num_cols].mean())
    print(f"   ✓ Numeric columns handled")
    
    cat_cols = pred_data.select_dtypes(include=['object']).columns
    print(f"   Encoding {len(cat_cols)} categorical columns...")
    for col in cat_cols:
        if col in label_encoders:
            le = label_encoders[col]
            unseen = set(pred_data[col]) - set(le.classes_)
            if unseen:
                print(f"     Handling {len(unseen)} unseen values in {col}")
                le.classes_ = np.append(le.classes_, list(unseen))
            pred_data[col] = le.transform(pred_data[col].astype(str))
    print(f"   ✓ Categorical columns encoded")
    
    print(f"   Making predictions...")
    predictions = model.predict(pred_data)
    print(f"   ✓ Predictions: {len(predictions)}")
    print(f"     Classes: {np.unique(predictions)}")
    print(f"     Count: {np.bincount(predictions)}")
    
    categories = ['malicious', 'safe']
    pred_labels = [categories[int(i)] for i in predictions]
    print(f"   ✓ Converted to labels:")
    print(f"     Malicious: {sum(1 for p in pred_labels if p == 'malicious')}")
    print(f"     Safe: {sum(1 for p in pred_labels if p == 'safe')}")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "="*60)
print("PREDICTION TEST COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nYou can now make predictions in the web interface.")
print("Upload a CSV file with the same columns as the training data.\n")
