import logging
import traceback
from app.core.config import DATA_DIR
from app.utils.data import load_data, split_data, detect_task_type, create_preprocessor, encode_target
from app.services.ray_trainer import parallel_train_with_hpo
from app.services.job_manager import update_job

logger = logging.getLogger(__name__)

def run_automl_pipeline_background(job_id: str, dataset_id: str, target_column: str, n_trials: int = 20):
    try:
        update_job(job_id, status="running")
        
        dataset_path = DATA_DIR / dataset_id
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset {dataset_id} not found.")
            
        logger.info(f"[{job_id}] Loading data from {dataset_path}")
        df = load_data(str(dataset_path))
        
        if df.empty:
            raise ValueError(f"Dataset {dataset_id} is empty.")
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")
            
        y_raw = df[target_column]
        X = df.drop(columns=[target_column])
        
        task_type = detect_task_type(y_raw)
        logger.info(f"[{job_id}] Detected Task Type: {task_type}")
        
        y = encode_target(y_raw, task_type)
        preprocessor = create_preprocessor(X)
        
        logger.info(f"[{job_id}] Splitting data...")
        X_train, X_test, y_train, y_test = split_data(X, y)
        
        logger.info(f"[{job_id}] Starting parallel training Pipeline...")
        model_id, best_score, leaderboard = parallel_train_with_hpo(
            X_train, y_train, X_test, y_test, dataset_id, job_id, preprocessor, task_type, n_trials
        )
        
        update_job(job_id, status="completed", best_score=best_score, model_id=model_id, leaderboard=leaderboard)
        logger.info(f"[{job_id}] Pipeline completed successfully. Best metric: {best_score}")
        
    except Exception as e:
        logger.error(f"[{job_id}] Error in pipeline: {str(e)}\n{traceback.format_exc()}")
        update_job(job_id, status="failed", error=str(e))
