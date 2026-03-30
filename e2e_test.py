import os
import requests
import pandas as pd
import numpy as np
import time

BASE_URL = "http://localhost:8000/api"

# Ensure directories
os.makedirs("test_data", exist_ok=True)

# 1. Dataset A: Small (Iris)
from sklearn.datasets import load_iris
iris = load_iris()
df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
df_iris['target'] = iris.target
df_iris.to_csv("test_data/iris.csv", index=False)

# 2. Dataset B: Medium (Titanic)
titanic_url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
try:
    df_titanic = pd.read_csv(titanic_url)
    df_titanic.to_csv("test_data/titanic.csv", index=False)
except Exception:
    df_titanic = pd.DataFrame({
        "Age": np.random.randint(1, 80, 500),
        "Sex": np.random.choice(["male", "female"], 500),
        "Fare": np.random.uniform(5.0, 100.0, 500),
        "Pclass": np.random.choice([1, 2, 3], 500),
        "Survived": np.random.choice([0, 1], 500)
    })
    df_titanic.to_csv("test_data/titanic.csv", index=False)

# 3. Dataset C: Messy
df_messy = pd.DataFrame({
    "Feature1": [1.0, np.nan, 3.5, 4.2, np.nan],
    "Categorical1": ["A", "B", np.nan, "A", "C"],
    "Categorical2": ["X", "Y", "Y", np.nan, "X"],
    "Target": [0, 1, 0, 1, 0] # no nans in target to keep simple
})
df_messy.to_csv("test_data/messy.csv", index=False)

# 4. Dataset D: Empty
pd.DataFrame().to_csv("test_data/empty.csv", index=False)

def test_workflow(filepath: str, target_column: str):
    print(f"\n[+] Testing Workflow for: {filepath}")
    
    # Upload
    with open(filepath, "rb") as f:
        resp = requests.post(f"{BASE_URL}/upload", files={"file": f})
    assert resp.status_code == 200, f"Upload failed: {resp.text}"
    dataset_id = resp.json()["dataset_id"]
    print(f" - Uploaded dataset ID: {dataset_id}")
    
    # Train
    print(" - Training (running Optuna Trials)...")
    train_data = {
        "dataset_id": dataset_id,
        "target_column": target_column,
        "n_trials": 3  # Small trial number for testing speed
    }
    resp = requests.post(f"{BASE_URL}/train", json=train_data)
    assert resp.status_code == 200, f"Training failed: {resp.text}"
    
    # NEW ASYNC JOB PATTERN
    job_id = resp.json()["job_id"]
    print(f" - Job started. ID: {job_id}")
    
    # Poll job status
    while True:
        job_resp = requests.get(f"{BASE_URL}/job/{job_id}").json()
        if job_resp["status"] in ["completed", "failed"]:
            break
        print(f"   [Polling] Job status: {job_resp['status']}...")
        time.sleep(2)
        
    assert job_resp["status"] == "completed", f"Job Failed: {job_resp.get('error')}"
    
    best_model_id = job_resp["model_id"]
    best_score = job_resp["best_score"]
    print(f" - Trained successfully! Best Model ID: {best_model_id}, Score: {best_score}")
    
    # Predict
    df = pd.read_csv(filepath)
    sample_data_raw = df.drop(columns=[target_column]).iloc[0].to_dict()
    sample_data = [{k: (None if pd.isna(v) else v) for k, v in sample_data_raw.items()}]
    
    print(f" - Predicting with data: {sample_data}")
    resp = requests.post(f"{BASE_URL}/predict", json={
        "model_id": best_model_id,
        "data": sample_data
    })
    assert resp.status_code == 200, f"Prediction failed: {resp.text}"
    print(f" - Prediction successful! Result: {resp.json()['predictions']}")
    
    return best_model_id

def test_failure_cases():
    print("\n[+] Testing Break/Failure Cases")
    
    # 1. Invalid dataset_id
    resp = requests.post(f"{BASE_URL}/train", json={
        "dataset_id": "nonexistent.csv",
        "target_column": "target"
    })
    print(f" - Invalid dataset_id test: Expected 404, Got {resp.status_code}. Detail: {resp.json().get('detail')}")
    assert resp.status_code == 404
    
    with open("test_data/iris.csv", "rb") as f:
        dataset_id = requests.post(f"{BASE_URL}/upload", files={"file": f}).json()["dataset_id"]
        
    # 2. Missing target column
    resp = requests.post(f"{BASE_URL}/train", json={
        "dataset_id": dataset_id,
        "target_column": "nonexistent_target"
    })
    print(f" - Missing target column test: Expected 400, Got {resp.status_code}. Detail: {resp.json().get('detail')}")
    assert resp.status_code == 400
    
    # 3. Empty dataset
    with open("test_data/empty.csv", "rb") as f:
        empty_dataset_id = requests.post(f"{BASE_URL}/upload", files={"file": f}).json()["dataset_id"]
    resp = requests.post(f"{BASE_URL}/train", json={
        "dataset_id": empty_dataset_id,
        "target_column": "target"
    })
    print(f" - Empty dataset test: Expected 400, Got {resp.status_code}. Detail: {resp.json().get('detail')}")
    assert resp.status_code == 400
    
    # Predict failure cases
    best_model_id = test_workflow("test_data/iris.csv", "target")
    
    # 4. Wrong input format (missing expected columns)
    resp = requests.post(f"{BASE_URL}/predict", json={
        "model_id": best_model_id,
        "data": [{"wrong_column": 12.0}]
    })
    print(f" - Wrong input format for prediction test: Expected 400, Got {resp.status_code}. Detail: {resp.json().get('detail')}")
    assert resp.status_code == 400
    
    print("\n[+] Edge Case: Unseen categorical features")
    with open("test_data/messy.csv", "rb") as f:
        messy_id = requests.post(f"{BASE_URL}/upload", files={"file": f}).json()["dataset_id"]
        
    resp = requests.post(f"{BASE_URL}/train", json={"dataset_id": messy_id, "target_column": "Target", "n_trials": 1})
    messy_job_id = resp.json()["job_id"]
    
    while True:
        job_resp = requests.get(f"{BASE_URL}/job/{messy_job_id}").json()
        if job_resp["status"] in ["completed", "failed"]:
            break
        time.sleep(1)
        
    messy_model_id = job_resp["model_id"]
    
    # Predict with unseen categoricals Z and W
    sample = {"Feature1": 2.5, "Categorical1": "Z", "Categorical2": "W"}
    resp = requests.post(f"{BASE_URL}/predict", json={
        "model_id": messy_model_id,
        "data": [sample]
    })
    print(f" - Unseen categoricals test prediction response payload: {resp.json()}")
    assert resp.status_code == 200

if __name__ == "__main__":
    print("Testing End-To-End Workflows...")
    try:
        test_workflow("test_data/iris.csv", "target")
        test_workflow("test_data/titanic.csv", "Survived")
        test_workflow("test_data/messy.csv", "Target")
        test_failure_cases()
        print("\n=== ALL TESTS PASSED! ===")
    except AssertionError as e:
        print(f"\n=== TEST FAILED! ===")
        print(str(e))
