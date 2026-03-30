import joblib
import json
import logging
import pandas as pd
from typing import List, Dict, Any
from app.core.config import REGISTRY_PATH

logger = logging.getLogger(__name__)

def predict(model_id: str, data: List[Dict[str, Any]]) -> List[Any]:
    logger.info(f"Received prediction request for model_id: {model_id}")
    if not REGISTRY_PATH.exists():
        logger.error("Model registry not found.")
        raise FileNotFoundError("Model registry not found.")
        
    with open(REGISTRY_PATH, 'r') as f:
        registry = json.load(f)
        
    if model_id not in registry:
        raise ValueError(f"Model ID '{model_id}' not found in registry.")
        
    model_info = registry[model_id]
    model_path = model_info["model_path"]
    
    # Load pipeline
    logger.info(f"Loading complete pipeline from {model_path}")
    pipeline = joblib.load(model_path)
    
    df = pd.DataFrame(data)
    logger.info(f"Input data converted to DataFrame with shape {df.shape}")
    
    try:
        logger.info("Executing predictions against pipeline...")
        predictions = pipeline.predict(df)
        logger.info("Predictions executed successfully.")
    except Exception as e:
        logger.error(f"Error during prediction pipeline execution: {str(e)}")
        raise ValueError(f"Input data does not match expected format or is corrupt: {str(e)}")
        
    return predictions.tolist()
