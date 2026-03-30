from pydantic import BaseModel
from typing import Dict, Any, List, Optional

class TrainRequest(BaseModel):
    dataset_id: str
    target_column: str
    n_trials: int = 20

class TrainResponse(BaseModel):
    job_id: str
    status: str

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    best_score: Optional[float] = None
    model_id: Optional[str] = None
    error: Optional[str] = None
    leaderboard: Optional[list] = None

class PredictRequest(BaseModel):
    model_id: str
    data: List[Dict[str, Any]]

class PredictResponse(BaseModel):
    predictions: List[Any]
