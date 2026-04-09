#!/usr/bin/env python
"""
Comprehensive test script for verifying ALL model components work correctly
Tests: TAO Tree, Ridge, Stacking, Isolation Forest, and XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.ensemble import StackingClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from imodels import GreedyTreeClassifier, FIGSClassifier, TaoTreeClassifier
import traceback
import joblib
import os

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  Warning: XGBoost not installed. Install with: pip install xgboost")

print("\n" + "="*70)
print("COMPREHENSIVE MODEL TESTING - ALL 5 MODELS")
print("="*70)

# Load dataset
print("\n1️⃣  Loading dataset...")
try:
    dataset = pd.read_csv('insider_threat_dataset.csv')
    print(f"   ✓ Dataset loaded: {dataset.shape}")
    print(f"   Columns: {len(dataset.columns)} features")
except Exception as e:
    print(f"   ✗ Error loading dataset: {e}")
    exit(1)

# Preprocess
print("\n2️⃣  Preprocessing...")
try:
    data = dataset.copy()
    
    # Handle missing values
    num_cols = data.select_dtypes(include=['number']).columns
    data[num_cols] = data[num_cols].fillna(data[num_cols].mean())
    
    cat_cols = data.select_dtypes(exclude=['number']).columns
    for col in cat_cols:
        data[col] = data[col].fillna(data[col].mode()[0])
    
    # Encoding
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        label_encoders[col] = le
    
    # Split
    y = data['is_malicious']
    X = data.drop(columns=['is_malicious'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"   ✓ Features: {X.shape[1]}")
    print(f"   ✓ Target: Binary (Malicious/Safe)")
    
except Exception as e:
    print(f"   ✗ Error in preprocessing: {e}")
    traceback.print_exc()
    exit(1)

# Train-test split
print("\n3️⃣  Train-test split...")
try:
    print(f"   ✓ Training set: {X_train.shape[0]} samples")
    print(f"   ✓ Test set: {X_test.shape[0]} samples")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Results dictionary
results = {}

# 4.1 Test TAO Tree
print("\n4️⃣  Testing Model #1: TAO Tree")
print("   " + "-"*50)
try:
    print("   Training TAO Tree...")
    model = TaoTreeClassifier()
    model.fit(X_train, y_train)
    print("   ✓ Training completed")
    
    print("   Making predictions...")
    pred = model.predict(X_test)
    print("   ✓ Predictions completed")
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, pred) * 100
    precision = precision_score(y_test, pred, average='macro', zero_division=0) * 100
    recall = recall_score(y_test, pred, average='macro', zero_division=0) * 100
    f1 = f1_score(y_test, pred, average='macro', zero_division=0) * 100
    
    results['TAO Tree'] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'status': '✓ WORKING'
    }
    
    print(f"   ✓ Metrics:")
    print(f"     • Accuracy:  {accuracy:.2f}%")
    print(f"     • Precision: {precision:.2f}%")
    print(f"     • Recall:    {recall:.2f}%")
    print(f"     • F1-Score:  {f1:.2f}%")
    
    # Save model
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, 'model/TAO_Tree.joblib')
    print(f"   ✓ Model saved to model/TAO_Tree.joblib")
    print(f"   ✅ TAO Tree WORKING CORRECTLY!")
    
except Exception as e:
    print(f"   ❌ Error with TAO Tree: {e}")
    results['TAO Tree'] = {'status': f'✗ FAILED: {str(e)}'}
    traceback.print_exc()

# 4.2 Test Ridge
print("\n5️⃣  Testing Model #2: Ridge Classifier")
print("   " + "-"*50)
try:
    print("   Training Ridge Classifier...")
    model = RidgeClassifier()
    model.fit(X_train, y_train)
    print("   ✓ Training completed")
    
    print("   Making predictions...")
    pred = model.predict(X_test)
    print("   ✓ Predictions completed")
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, pred) * 100
    precision = precision_score(y_test, pred, average='macro', zero_division=0) * 100
    recall = recall_score(y_test, pred, average='macro', zero_division=0) * 100
    f1 = f1_score(y_test, pred, average='macro', zero_division=0) * 100
    
    results['Ridge'] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'status': '✓ WORKING'
    }
    
    print(f"   ✓ Metrics:")
    print(f"     • Accuracy:  {accuracy:.2f}%")
    print(f"     • Precision: {precision:.2f}%")
    print(f"     • Recall:    {recall:.2f}%")
    print(f"     • F1-Score:  {f1:.2f}%")
    
    # Save model
    joblib.dump(model, 'model/Ridge.joblib')
    print(f"   ✓ Model saved to model/Ridge.joblib")
    print(f"   ✅ Ridge WORKING CORRECTLY!")
    
except Exception as e:
    print(f"   ❌ Error with Ridge: {e}")
    results['Ridge'] = {'status': f'✗ FAILED: {str(e)}'}
    traceback.print_exc()

# 4.3 Test Stacking
print("\n6️⃣  Testing Model #3: Stacking Ensemble")
print("   " + "-"*50)
try:
    print("   Creating base models...")
    base_models = [
        ('greedy', GreedyTreeClassifier()),
        ('figs', FIGSClassifier())
    ]
    print("   ✓ Base models created")
    
    print("   Creating StackingClassifier...")
    model = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3
    )
    print("   ✓ StackingClassifier created")
    
    print("   Training Stacking Ensemble...")
    model.fit(X_train, y_train)
    print("   ✓ Training completed")
    
    print("   Making predictions...")
    pred = model.predict(X_test)
    print("   ✓ Predictions completed")
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, pred) * 100
    precision = precision_score(y_test, pred, average='macro', zero_division=0) * 100
    recall = recall_score(y_test, pred, average='macro', zero_division=0) * 100
    f1 = f1_score(y_test, pred, average='macro', zero_division=0) * 100
    
    results['Stacking'] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'status': '✓ WORKING'
    }
    
    print(f"   ✓ Metrics:")
    print(f"     • Accuracy:  {accuracy:.2f}%")
    print(f"     • Precision: {precision:.2f}%")
    print(f"     • Recall:    {recall:.2f}%")
    print(f"     • F1-Score:  {f1:.2f}%")
    
    # Save model
    joblib.dump(model, 'model/Stacking_Greedy_FIGS_Logistic.joblib')
    print(f"   ✓ Model saved to model/Stacking_Greedy_FIGS_Logistic.joblib")
    print(f"   ✅ Stacking WORKING CORRECTLY!")
    
except Exception as e:
    print(f"   ❌ Error with Stacking: {e}")
    results['Stacking'] = {'status': f'✗ FAILED: {str(e)}'}
    traceback.print_exc()

# 4.4 Test Isolation Forest
print("\n7️⃣  Testing Model #4: Isolation Forest")
print("   " + "-"*50)
try:
    print("   Training Isolation Forest...")
    model = IsolationForest(
        contamination=0.1,
        random_state=42,
        n_estimators=100
    )
    model.fit(X_train)
    print("   ✓ Training completed")
    
    print("   Making predictions...")
    # Isolation Forest returns -1 for anomalies, 1 for normal
    # Convert to binary (0 for normal, 1 for anomaly)
    pred = model.predict(X_test)
    pred = (pred == -1).astype(int)  # Convert: -1 → 1, 1 → 0
    print("   ✓ Predictions completed")
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, pred) * 100
    precision = precision_score(y_test, pred, average='macro', zero_division=0) * 100
    recall = recall_score(y_test, pred, average='macro', zero_division=0) * 100
    f1 = f1_score(y_test, pred, average='macro', zero_division=0) * 100
    
    results['Isolation Forest'] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'status': '✓ WORKING'
    }
    
    print(f"   ✓ Metrics:")
    print(f"     • Accuracy:  {accuracy:.2f}%")
    print(f"     • Precision: {precision:.2f}%")
    print(f"     • Recall:    {recall:.2f}%")
    print(f"     • F1-Score:  {f1:.2f}%")
    
    # Save model
    joblib.dump(model, 'model/Isolation_Forest.joblib')
    print(f"   ✓ Model saved to model/Isolation_Forest.joblib")
    print(f"   ✅ Isolation Forest WORKING CORRECTLY!")
    
except Exception as e:
    print(f"   ❌ Error with Isolation Forest: {e}")
    results['Isolation Forest'] = {'status': f'✗ FAILED: {str(e)}'}
    traceback.print_exc()

# 4.5 Test XGBoost
print("\n8️⃣  Testing Model #5: XGBoost")
print("   " + "-"*50)
if XGBOOST_AVAILABLE:
    try:
        print("   Training XGBoost...")
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss'
        )
        model.fit(X_train, y_train)
        print("   ✓ Training completed")
        
        print("   Making predictions...")
        pred = model.predict(X_test)
        print("   ✓ Predictions completed")
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, pred) * 100
        precision = precision_score(y_test, pred, average='macro', zero_division=0) * 100
        recall = recall_score(y_test, pred, average='macro', zero_division=0) * 100
        f1 = f1_score(y_test, pred, average='macro', zero_division=0) * 100
        
        results['XGBoost'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'status': '✓ WORKING'
        }
        
        print(f"   ✓ Metrics:")
        print(f"     • Accuracy:  {accuracy:.2f}%")
        print(f"     • Precision: {precision:.2f}%")
        print(f"     • Recall:    {recall:.2f}%")
        print(f"     • F1-Score:  {f1:.2f}%")
        
        # Save model
        joblib.dump(model, 'model/XGBoost.joblib')
        print(f"   ✓ Model saved to model/XGBoost.joblib")
        print(f"   ✅ XGBoost WORKING CORRECTLY!")
        
    except Exception as e:
        print(f"   ❌ Error with XGBoost: {e}")
        results['XGBoost'] = {'status': f'✗ FAILED: {str(e)}'}
        traceback.print_exc()
else:
    print("   ⚠️  XGBoost not installed")
    print("   Install with: pip install xgboost")
    results['XGBoost'] = {'status': '⚠️ NOT INSTALLED'}

# Summary Report
print("\n" + "="*70)
print("📊 SUMMARY REPORT")
print("="*70)

working_models = sum(1 for m in results.values() if m.get('status') == '✓ WORKING')
total_models = len(results)

print(f"\n✅ Models Working: {working_models}/{total_models}")
print()

for model_name, metrics in results.items():
    status = metrics.get('status', 'UNKNOWN')
    if '✓ WORKING' in status:
        print(f"  ✅ {model_name:30} - WORKING")
        print(f"     Accuracy: {metrics.get('accuracy', 0):.2f}% | F1: {metrics.get('f1_score', 0):.2f}%")
    else:
        print(f"  ❌ {model_name:30} - {status}")

print("\n" + "="*70)
if working_models == total_models:
    print("✅ ALL MODELS TESTED AND WORKING CORRECTLY!")
    print("="*70)
    print("\n🚀 You can now use the Flask web interface:")
    print("   • Command: python app.py")
    print("   • Access:  http://localhost:5000/login")
    print("   • Demo:    Username: admin, Password: admin123")
    print()
else:
    print(f"⚠️  {total_models - working_models} model(s) need attention")
    print("="*70)
    print("\n📝 Next steps:")
    print("   1. Check error messages above")
    print("   2. Install missing packages if needed")
    print("   3. Re-run this test: python test_all_models.py")
    print()
