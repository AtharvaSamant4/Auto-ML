from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Request
import shutil
import uuid
import logging

from app.core.config import DATA_DIR
from app.models.schemas import TrainRequest, TrainResponse, PredictRequest, PredictResponse, JobStatusResponse
from app.services.automl import run_automl_pipeline_background
from app.services.inference import predict
from app.services.job_manager import create_job, get_job
import pandas as pd

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")
        
    file_id = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = DATA_DIR / file_id
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    logger.info(f"Dataset uploaded: {file_id}")
    
    # Calculate Dataset Preview Stats for Rich UI
    try:
        df = pd.read_csv(file_path)
        columns = df.columns.tolist()
        column_stats = []
        total_missing = 0
        
        for col in columns:
            missing = int(df[col].isna().sum())
            total_missing += missing
            dtype = str(df[col].dtype)
            is_numeric = "int" in dtype or "float" in dtype
            unique_vals = int(df[col].nunique())
            column_stats.append({
                "name": col,
                "type": "numeric" if is_numeric else "categorical",
                "missing": missing,
                "unique": unique_vals
            })
        
        # fillna("") because JSON can't natively serialize NaN/None floats smoothly
        preview = df.head(10).fillna("").to_dict(orient="records")
        
        return {
            "dataset_id": file_id,
            "message": "Dataset uploaded successfully",
            "rows": len(df),
            "columns": columns,
            "total_missing": total_missing,
            "column_stats": column_stats,
            "preview": preview
        }
        
    except Exception as e:
        logger.warning(f"Failed to generate rich CSV preview stats: {str(e)}")
        return {"dataset_id": file_id, "message": "Dataset uploaded successfully"}

@router.post("/train", response_model=TrainResponse)
async def train_model(request: TrainRequest, background_tasks: BackgroundTasks):
    # 1. Synchronous validation
    dataset_path = DATA_DIR / request.dataset_id
    if not dataset_path.exists():
        logger.error(f"Validation failed: Dataset {request.dataset_id} not found.")
        raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found.")
        
    try:
        df_head = pd.read_csv(dataset_path, nrows=0)
    except pd.errors.EmptyDataError:
        logger.error(f"Validation failed: Dataset {request.dataset_id} is empty.")
        raise HTTPException(status_code=400, detail=f"Dataset {request.dataset_id} is empty.")
    except Exception as e:
        logger.error(f"Validation failed un-readable file: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid dataset structure: {str(e)}")
        
    if request.target_column not in df_head.columns:
        logger.error(f"Validation failed: Target column '{request.target_column}' not found.")
        raise HTTPException(status_code=400, detail=f"Target column '{request.target_column}' not found in dataset.")
        
    # 2. Async Dispatch
    try:
        job_id = create_job(request.dataset_id)
        background_tasks.add_task(
            run_automl_pipeline_background,
            job_id=job_id,
            dataset_id=request.dataset_id,
            target_column=request.target_column,
            n_trials=request.n_trials
        )
        return TrainResponse(job_id=job_id, status="started")
    except Exception as e:
        logger.error(f"Error initializing training job: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/job/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
        
    return JobStatusResponse(
        job_id=job_id,
        status=job.get("status"),
        best_score=job.get("best_score"),
        model_id=job.get("model_id"),
        error=job.get("error"),
        leaderboard=job.get("leaderboard")
    )

@router.post("/predict", response_model=PredictResponse)
async def predict_model(request: Request):
    try:
        content_type = request.headers.get("content-type", "")
        data_list = []
        model_id = None
        
        if "multipart/form-data" in content_type:
            form = await request.form()
            model_id = form.get("model_id")
            file = form.get("file")
            
            if not model_id or not file:
                raise ValueError("Both 'model_id' strings and 'file' payload are required for form-data inference.")
                
            df = pd.read_csv(file.file)
            # Re-convert parsed nulls purely so inference behaves identical to JSON API
            raw_dict = df.to_dict(orient="records")
            data_list = [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in raw_dict]
            
        elif "application/json" in content_type:
            body = await request.json()
            model_id = body.get("model_id")
            data_list = body.get("data")
            
            if not model_id or not data_list:
                raise ValueError("Both 'model_id' and 'data' payloads are required for JSON format.")
        else:
            raise ValueError("Unsupported Content-Type submission. Please use POST JSON application or Form-Data multi-part (CSV).")
            
        predictions = predict(model_id, data_list)
        return PredictResponse(predictions=predictions)
        
    except FileNotFoundError as e:
        logger.error(f"Model or related artifact not found: {str(e)}")
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        logger.error(f"Validation error during inference: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error during inference: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/model/{model_id}/schema")
async def get_model_schema(model_id: str):
    from app.core.config import REGISTRY_PATH
    import json
    if not REGISTRY_PATH.exists():
         raise HTTPException(status_code=404, detail="Registry empty")
    with open(REGISTRY_PATH, 'r') as f:
         registry = json.load(f)
    if model_id not in registry:
         raise HTTPException(status_code=404, detail="Model not found")
    return {"features": registry[model_id].get("schema", [])}

@router.get("/model/{model_id}/feature-importance")
async def get_model_feature_importance(model_id: str):
    from app.core.config import REGISTRY_PATH
    import json
    if not REGISTRY_PATH.exists():
         raise HTTPException(status_code=404, detail="Registry empty")
    with open(REGISTRY_PATH, 'r') as f:
         registry = json.load(f)
    if model_id not in registry:
         raise HTTPException(status_code=404, detail="Model not found")
    return {"features": registry[model_id].get("feature_importance", [])}
