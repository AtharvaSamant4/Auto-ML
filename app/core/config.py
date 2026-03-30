import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
PREPROCESSORS_DIR = ARTIFACTS_DIR / "preprocessors"
REGISTRY_PATH = ARTIFACTS_DIR / "registry.json"
JOB_STORE_PATH = ARTIFACTS_DIR / "job_store.json"
MLFLOW_TRACKING_URI = f"sqlite:///{BASE_DIR}/mlruns.db"

# Create necessary directories
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PREPROCESSORS_DIR.mkdir(parents=True, exist_ok=True)
