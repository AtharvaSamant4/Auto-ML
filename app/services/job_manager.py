import json
import logging
import uuid
from app.core.config import JOB_STORE_PATH

logger = logging.getLogger(__name__)

def _load_store() -> dict:
    if not JOB_STORE_PATH.exists():
        return {}
    with open(JOB_STORE_PATH, "r") as f:
        return json.load(f)

def _save_store(store: dict):
    with open(JOB_STORE_PATH, "w") as f:
        json.dump(store, f, indent=4)

def create_job(dataset_id: str) -> str:
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    store = _load_store()
    store[job_id] = {
        "status": "started",
        "dataset_id": dataset_id,
        "best_score": None,
        "model_id": None,
        "error": None,
        "leaderboard": None
    }
    _save_store(store)
    logger.info(f"Created job {job_id}")
    return job_id

def update_job(job_id: str, status: str, best_score: float = None, model_id: str = None, error: str = None, leaderboard: list = None):
    store = _load_store()
    if job_id in store:
        store[job_id]["status"] = status
        if best_score is not None:
            store[job_id]["best_score"] = best_score
        if model_id is not None:
            store[job_id]["model_id"] = model_id
        if error is not None:
            store[job_id]["error"] = error
        if leaderboard is not None:
            store[job_id]["leaderboard"] = leaderboard
        _save_store(store)
        logger.info(f"Updated job {job_id} to status: {status}")

def get_job(job_id: str) -> dict:
    store = _load_store()
    return store.get(job_id)
