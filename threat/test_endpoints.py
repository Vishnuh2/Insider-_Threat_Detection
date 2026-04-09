"""
Test Script: EDA and Stacking Endpoints
Run this while Flask server is running on port 5000
"""
import requests
import json
import time

BASE_URL = 'http://localhost:5000'

def test_workflow():
    print("=" * 60)
    print("TESTING: Complete ML Pipeline")
    print("=" * 60)
    
    # Step 1: Upload Dataset
    print("\n[1/5] Uploading dataset...")
    with open('insider_threat_dataset.csv', 'rb') as f:
        files = {'file': f}
        response = requests.post(f'{BASE_URL}/api/upload', files=files)
    print(f"Status: {response.status_code}")
    data = response.json()
    print(f"Response: {json.dumps(data, indent=2)[:200]}...")
    
    if not data.get('success'):
        print("❌ Upload failed!")
        return
    print("✓ Upload successful")
    
    # Step 2: Preprocess
    print("\n[2/5] Preprocessing data...")
    response = requests.post(f'{BASE_URL}/api/preprocess')
    print(f"Status: {response.status_code}")
    data = response.json()
    print(f"Success: {data.get('success')}")
    if not data.get('success'):
        print(f"Error: {data.get('error')}")
        return
    print("✓ Preprocessing successful")
    
    # Step 3: Test EDA
    print("\n[3/5] Testing EDA endpoint...")
    response = requests.get(f'{BASE_URL}/api/eda')
    print(f"Status: {response.status_code}")
    data = response.json()
    
    if data.get('success'):
        stats = data['stats']
        print(f"✓ Dataset shape: {stats['shape']}")
        print(f"✓ Missing values: {sum(stats['missing_values'].values())}")
        print(f"✓ Columns: {len(stats['columns'])}")
        print("✓ EDA working!")
    else:
        print(f"❌ EDA failed: {data.get('error')}")
        if data.get('details'):
            print(f"Details: {data['details'][:500]}")
    
    # Step 4: Train-Test Split
    print("\n[4/5] Performing train-test split...")
    response = requests.post(f'{BASE_URL}/api/split', json={'test_size': 0.2})
    print(f"Status: {response.status_code}")
    data = response.json()
    if not data.get('success'):
        print(f"❌ Split failed: {data.get('error')}")
        return
    print(f"✓ Train samples: {data['train_size']}")
    print(f"✓ Test samples: {data['test_size']}")
    
    # Step 5: Train Stacking Model
    print("\n[5/5] Training Stacking model...")
    response = requests.post(f'{BASE_URL}/api/train/stacking')
    print(f"Status: {response.status_code}")
    data = response.json()
    
    if data.get('success'):
        print(f"✓ Model trained: {data['model']}")
        metrics = data.get('metrics', {})
        print(f"✓ Accuracy: {metrics.get('accuracy')}%")
        print(f"✓ Precision: {metrics.get('precision')}%")
        print(f"✓ Recall: {metrics.get('recall')}%")
        print(f"✓ F1-Score: {metrics.get('f1_score')}%")
        print("✓ Stacking model working!")
    else:
        print(f"❌ Stacking training failed: {data.get('error')}")
        if data.get('details'):
            print(f"Details:\n{data['details'][:800]}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)

if __name__ == '__main__':
    print("Waiting for Flask server to be ready...")
    time.sleep(2)
    test_workflow()
