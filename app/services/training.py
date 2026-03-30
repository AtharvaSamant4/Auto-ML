import optuna
import mlflow
import joblib
import json
import logging
import warnings
from typing import Tuple, Dict, Any
from optuna.samplers import TPESampler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from app.core.config import MLFLOW_TRACKING_URI, MODELS_DIR, REGISTRY_PATH
from app.utils.metrics import calculate_metric

logger = logging.getLogger(__name__)

# Configure MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("automl_experiment")

# Ignore some sklearn warnings for cleaner logs
warnings.filterwarnings("ignore")

def save_model_registry(model_id: str, model_path: str, dataset_id: str):
    """Saves model registry to simple JSON file."""
    registry = {}
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, 'r') as f:
            registry = json.load(f)
            
    registry[model_id] = {
        "model_path": str(model_path),
        "dataset_id": dataset_id
    }
    
    with open(REGISTRY_PATH, 'w') as f:
        json.dump(registry, f, indent=4)

def objective(trial: optuna.Trial, X_train, y_train, X_test, y_test) -> float:
    classifier_name = trial.suggest_categorical("classifier", ["LogisticRegression", "RandomForest", "GradientBoosting"])
    
    if classifier_name == "LogisticRegression":
        C = trial.suggest_float("C", 1e-4, 1e2, log=True)
        model = LogisticRegression(C=C, max_iter=1000)
    elif classifier_name == "RandomForest":
        n_estimators = trial.suggest_int("n_estimators", 10, 200)
        max_depth = trial.suggest_int("max_depth", 2, 32, log=True)
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    else:
        n_estimators = trial.suggest_int("gb_n_estimators", 10, 200)
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)
        model = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate, random_state=42)
        
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = calculate_metric(y_test, y_pred, "accuracy")
    
    return accuracy

def train_with_hpo(X_train, y_train, X_test, y_test, dataset_id: str, n_trials: int = 20) -> Tuple[str, float]:
    """Runs HPO using Optuna and logs with MLflow."""
    
    logger.info(f"Starting MLflow tracking for dataset {dataset_id}")
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    
    def func(trial):
        with mlflow.start_run(nested=True):
            val = objective(trial, X_train, y_train, X_test, y_test)
            mlflow.log_params(trial.params)
            mlflow.log_metric("accuracy", val)
            logger.info(f"Trial {trial.number} finished with score: {val}")
            return val
            
    with mlflow.start_run(run_name=f"automl_{dataset_id}"):
        logger.info(f"Starting {n_trials} trials for dataset: {dataset_id}")
        study.optimize(func, n_trials=n_trials)
        
        logger.info(f"Trials completed. Best trial: {study.best_trial.value}")
        logger.info(f"Best params: {study.best_trial.params}")
        
        # Train final best model on train splits
        best_params = study.best_trial.params
        classifier_name = best_params.pop("classifier")
        
        if classifier_name == "LogisticRegression":
            best_model = LogisticRegression(max_iter=1000, **best_params)
        elif classifier_name == "RandomForest":
            best_model = RandomForestClassifier(random_state=42, **best_params)
        else:
            if "gb_n_estimators" in best_params:
                best_params["n_estimators"] = best_params.pop("gb_n_estimators")
            best_model = GradientBoostingClassifier(random_state=42, **best_params)
            
        best_model.fit(X_train, y_train)
        
        y_pred = best_model.predict(X_test)
        best_accuracy = calculate_metric(y_test, y_pred, "accuracy")
        
        mlflow.log_metric("best_accuracy", best_accuracy)
        mlflow.log_params({"best_" + k: v for k, v in study.best_trial.params.items()})
        
        # Save model
        model_id = f"model_{dataset_id}_{study.best_trial.number}"
        model_path = MODELS_DIR / f"{model_id}.joblib"
        joblib.dump(best_model, model_path)
        
        # Register model
        save_model_registry(model_id, str(model_path), dataset_id)
        
        return model_id, best_accuracy
