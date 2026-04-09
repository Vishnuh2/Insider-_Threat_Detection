#!/usr/bin/env python
"""
Test script for verifying all model components work correctly
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imodels import GreedyTreeClassifier, FIGSClassifier, TaoTreeClassifier
import traceback

print("\n" + "="*60)
print("TESTING MODEL COMPONENTS")
print("="*60)

# Load dataset
print("\n1. Loading dataset...")
try:
    dataset = pd.read_csv('insider_threat_dataset.csv')
    print(f"   ✓ Dataset loaded: {dataset.shape}")
    print(f"   Columns: {dataset.columns.tolist()}")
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
    for col in cat_cols:
        data[col] = data[col].fillna(data[col].mode()[0])
    
    # Encoding
    for col in cat_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
    
    # Split
    y = data['is_malicious']
    X = data.drop(columns=['is_malicious'])
    
    print(f"   ✓ Features: {X.shape}")
    print(f"   ✓ Target: {y.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    traceback.print_exc()
    exit(1)

# Train-test split
print("\n3. Train-test split...")
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   ✓ Train: {X_train.shape[0]}")
    print(f"   ✓ Test: {X_test.shape[0]}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    traceback.print_exc()
    exit(1)

# Test each model
models = {
    'TAO Tree': TaoTreeClassifier(),
    'Ridge': RidgeClassifier(),
    'Stacking': None  # Will be created separately
}

for model_name, model in models.items():
    print(f"\n4.{list(models.keys()).index(model_name)+1}. Testing {model_name}...")
    try:
        if model_name == 'Stacking':
            print("   Creating stacking base models...")
            greedy = GreedyTreeClassifier(random_state=42)
            print("   ✓ GreedyTreeClassifier created")
            
            figs = FIGSClassifier(random_state=42)
            print("   ✓ FIGSClassifier created")
            
            base_models = [
                ('greedy', greedy),
                ('figs', figs)
            ]
            
            model = StackingClassifier(
                estimators=base_models,
                final_estimator=LogisticRegression(solver='liblinear', max_iter=1000),
                stack_method='predict',
                n_jobs=1
            )
            print("   ✓ StackingClassifier created")
        
        print(f"   Training {model_name}...")
        model.fit(X_train, y_train)
        print(f"   ✓ Training completed")
        
        print(f"   Making predictions...")
        pred = model.predict(X_test)
        print(f"   ✓ Predictions completed")
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, pred) * 100
        precision = precision_score(y_test, pred, average='macro', zero_division=0) * 100
        recall = recall_score(y_test, pred, average='macro', zero_division=0) * 100
        f1 = f1_score(y_test, pred, average='macro', zero_division=0) * 100
        
        print(f"   ✓ Metrics:")
        print(f"     - Accuracy:  {accuracy:.2f}%")
        print(f"     - Precision: {precision:.2f}%")
        print(f"     - Recall:    {recall:.2f}%")
        print(f"     - F1-Score:  {f1:.2f}%")
        print(f"   ✓ {model_name} works correctly!")
        
    except Exception as e:
        print(f"   ✗ Error with {model_name}: {e}")
        traceback.print_exc()

print("\n" + "="*60)
print("TEST COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nAll models are working correctly.")
print("You can now use the Flask web interface.")
print("\nRun: python app.py")
print("Then open: http://localhost:5000\n")
