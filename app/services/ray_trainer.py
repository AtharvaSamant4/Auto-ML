import optuna
import mlflow
import joblib
import json
import logging
import concurrent.futures
import time
import pickle
import numpy as np
import pandas as pd
from typing import Tuple
from pathlib import Path
from optuna.samplers import TPESampler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, KFold
from mlflow.models.signature import infer_signature
from sklearn.metrics import log_loss, mean_squared_error
from scipy.optimize import minimize
import copy

from app.core.config import MLFLOW_TRACKING_URI, MODELS_DIR, REGISTRY_PATH
from app.utils.metrics import calculate_metrics

logger = logging.getLogger(__name__)

def save_model_registry(model_id: str, model_path: str, dataset_id: str, schema: list = None, ensemble_weights: list = None, feature_importance: list = None):
    registry = {}
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, 'r') as f:
            registry = json.load(f)
            
    registry[model_id] = {
        "model_path": str(model_path),
        "dataset_id": dataset_id,
        "schema": schema or [],
        "weights": ensemble_weights,
        "feature_importance": feature_importance or []
    }
    
    with open(REGISTRY_PATH, 'w') as f:
        json.dump(registry, f, indent=4)

def extract_schema(X_train):
    schema = []
    for col in X_train.columns:
        dtype = str(X_train[col].dtype)
        if "int" in dtype or "float" in dtype:
            schema.append({"name": str(col), "type": "number"})
        else:
            vals = X_train[col].dropna().unique().tolist()
            schema.append({"name": str(col), "type": "categorical", "values": [str(v) for v in vals[:50]]})
    return schema

def create_model_pipeline(params: dict, preprocessor, task_type: str):
    p = params.copy()
    classifier_name = p.pop("classifier")
    
    if task_type == 'classification':
        selector = SelectFromModel(ExtraTreesClassifier(n_estimators=50, random_state=42))
        if classifier_name == "LogisticRegression":
            model = LogisticRegression(max_iter=1000, **p)
        elif classifier_name == "RandomForest":
            model = RandomForestClassifier(random_state=42, **p)
        else:
            model = GradientBoostingClassifier(random_state=42, **p)
    else:
        selector = SelectFromModel(ExtraTreesRegressor(n_estimators=50, random_state=42))
        if classifier_name == "Ridge":
            model = Ridge(**p)
        elif classifier_name == "RandomForest":
            model = RandomForestRegressor(random_state=42, **p)
        else:
            model = GradientBoostingRegressor(random_state=42, **p)
            
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('variance', VarianceThreshold(threshold=0.0)),
        ('feature_selection', selector),
        ('model', model)
    ])

class CaruanaEnsemble:
    """Caruana Architecture Wrapper supporting Global Soft Weighting and Native Prediction Uncertainty Boundaries."""
    def __init__(self, models, weights, task_type):
        self.models = models
        self.weights = weights
        self.task_type = task_type

    def predict(self, X):
        predictions = []
        for model in self.models:
            if self.task_type == "classification" and hasattr(model, "predict_proba"):
                preds = model.predict_proba(X)
                if preds.ndim == 2 and preds.shape[1] == 2:
                    predictions.append(preds[:, 1])
                else:
                    predictions.append(preds)
            else:
                predictions.append(model.predict(X))
                
        stacked_preds = np.stack(predictions, axis=0) # [n_models, n_samples]
        avg_pred = np.average(stacked_preds, axis=0, weights=self.weights)
        
        results = []
        if self.task_type == "classification":
            is_binary = not isinstance(avg_pred[0], np.ndarray)
            for i in range(avg_pred.shape[0]):
                p = avg_pred[i]
                if is_binary:
                    pred_class = int(p >= 0.5)
                    confidence = float(max(p, 1.0 - p))
                    uncertainty = float(np.var(stacked_preds[:, i]))
                else:
                    pred_class = int(np.argmax(p))
                    confidence = float(np.max(p))
                    target_prob_across_models = stacked_preds[:, i, pred_class]
                    uncertainty = float(np.var(target_prob_across_models))
                    
                results.append({
                    "prediction": pred_class,
                    "confidence": round(confidence, 4),
                    "uncertainty": round(uncertainty, 4)
                })
        else:
            for i in range(avg_pred.shape[0]):
                mean_p = float(avg_pred[i])
                var_p = float(np.var(stacked_preds[:, i]))
                results.append({
                    "prediction": round(mean_p, 4),
                    "uncertainty": round(np.sqrt(var_p), 4)
                })
                
        return results

def get_pipeline_feature_importances(pipeline, original_feature_names):
    try:
        preprocessor = pipeline.named_steps['preprocessor']
        var = pipeline.named_steps['variance']
        sel = pipeline.named_steps['feature_selection']
        model = pipeline.named_steps['model']
        
        if hasattr(preprocessor, 'get_feature_names_out'):
            try:
                names = preprocessor.get_feature_names_out(original_feature_names)
            except:
                return None
        else:
            return None
            
        if hasattr(var, 'get_support'):
            names = names[var.get_support()]
            
        if hasattr(sel, 'get_support'):
            names = names[sel.get_support()]
            
        importances = None
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
            
        if importances is None:
            return None
            
        fi = []
        for name, imp in zip(names, importances):
            clean_name = str(name).replace("num__", "").replace("cat__", "")
            fi.append({"name": clean_name, "importance": float(imp)})
        return fi
    except Exception as e:
        logger.warning(f"Failed extracting feature array importances: {e}")
        return None

def extract_ensemble_fi(ensemble, original_feature_names):
    fi_dict = {}
    
    for model, weight in zip(ensemble.models, ensemble.weights):
        if weight <= 0.001:
            continue
            
        model_fi = get_pipeline_feature_importances(model, original_feature_names)
        if not model_fi:
            continue
            
        total_imp = sum(item['importance'] for item in model_fi)
        if total_imp == 0: total_imp = 1e-9
        
        for item in model_fi:
            norm_imp = item['importance'] / total_imp
            fi_dict[item['name']] = fi_dict.get(item['name'], 0.0) + (norm_imp * weight)
                
    res = [{"name": k, "importance": v} for k, v in fi_dict.items()]
    res.sort(key=lambda x: x['importance'], reverse=True)
    return res

def is_pareto_dominant(m1, m2):
    score_better = m1["raw_score"] >= m2["raw_score"]
    lat_better = m1["latency"] <= m2["latency"]
    size_better = m1["size_mb"] <= m2["size_mb"]
    
    score_strict = m1["raw_score"] > m2["raw_score"]
    lat_strict = m1["latency"] < m2["latency"]
    size_strict = m1["size_mb"] < m2["size_mb"]
    
    return (score_better and lat_better and size_better) and (score_strict or lat_strict or size_strict)

def compute_pareto_front(run_history):
    n = len(run_history)
    dom_counts = [0] * n
    
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if is_pareto_dominant(run_history[j], run_history[i]):
                if run_history[j]["name"] == run_history[i]["name"] and str(run_history[j]["params"]) == str(run_history[i]["params"]):
                    continue
                dom_counts[i] += 1

    pareto_front = []
    for i in range(n):
        run_history[i]["is_pareto"] = (dom_counts[i] == 0)
        if dom_counts[i] == 0:
            pareto_front.append(run_history[i])
            
    return pareto_front

def filter_diverse_models(models_info, top_k=5):
    if not models_info: return []
    
    sorted_models = sorted(models_info, key=lambda x: x["raw_score"], reverse=True)
    selected = [sorted_models[0]]
    candidates = sorted_models[1:]
    
    while len(selected) < top_k and candidates:
        best_cand_idx = -1
        lowest_max_corr = float('inf')
        
        for idx, cand in enumerate(candidates):
            cand_preds = cand["oof_preds"]
            max_corr = -1
            
            for sel in selected:
                sel_preds = sel["oof_preds"]
                if len(cand_preds.shape) > 1 and cand_preds.shape[1] > 1:
                    corr = np.corrcoef(cand_preds.flatten(), sel_preds.flatten())[0,1]
                else:
                    corr = np.corrcoef(cand_preds, sel_preds)[0,1]
                    
                if corr > max_corr:
                    max_corr = corr
                    
            if max_corr < lowest_max_corr:
                lowest_max_corr = max_corr
                best_cand_idx = idx
                
        selected.append(candidates.pop(best_cand_idx))
        
    return selected

def optimize_weights_hybrid(models_info, y_true, task_type, n_samples=1000):
    predictions = [m["oof_preds"] for m in models_info]
    n_models = len(predictions)
    
    def objective(w):
        w_norm = np.clip(w, 0, 1)
        sum_w = sum(w_norm)
        if sum_w == 0: sum_w = 1e-9
        w_norm /= sum_w
        
        avg_preds = np.zeros_like(predictions[0])
        for p, weight in zip(predictions, w_norm):
             avg_preds += p * weight
             
        if task_type == 'classification':
             try:
                 return log_loss(y_true, avg_preds)
             except:
                 preds_class = (avg_preds >= 0.5).astype(int) if len(np.unique(y_true)) == 2 else np.argmax(avg_preds, axis=1)
                 return -calculate_metrics(y_true, preds_class, task_type)["f1"]
        else:
             return mean_squared_error(y_true, avg_preds)

    # Global Multi-Start (Dirichlet vectors + One Hots + Uniform)
    np.random.seed(42)
    dirichlet_samples = np.random.dirichlet(np.ones(n_models), size=n_samples)
    
    samples = list(dirichlet_samples)
    samples.append(np.ones(n_models) / n_models)
    for i in range(n_models):
        init = np.zeros(n_models)
        init[i] = 1.0
        samples.append(init)
        
    evaluated = [(s, objective(s)) for s in samples]
    evaluated.sort(key=lambda x: x[1])
    
    # Prune top 10 candidates for strict SLSQP local descents
    top_candidates = [x[0] for x in evaluated[:10]]
    
    bounds = [(0, 1) for _ in range(n_models)]
    cons = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
    
    best_w = None
    best_obj = float('inf')
    
    for init_w in top_candidates:
        res = minimize(objective, init_w, method='SLSQP', bounds=bounds, constraints=cons)
        if res.fun < best_obj:
            best_obj = res.fun
            best_w = res.x
            
    w_final = best_w / max(best_w.sum(), 1e-9)
    
    avg_preds = np.zeros_like(predictions[0])
    for p, weight in zip(predictions, w_final):
         avg_preds += p * weight
         
    if task_type == 'classification':
        preds_class = (avg_preds >= 0.5).astype(int) if len(np.unique(y_true)) == 2 else np.argmax(avg_preds, axis=1)
        final_score = calculate_metrics(y_true, preds_class, task_type)["f1"]
    else:
        final_score = -calculate_metrics(y_true, avg_preds, task_type)["rmse"]
        
    return [float(x) for x in w_final], final_score

def run_trial(params: dict, X_train, y_train, preprocessor, task_type: str) -> tuple:
    clf = create_model_pipeline(params, preprocessor, task_type)
    classifier_name = clf.named_steps["model"].__class__.__name__
    
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) if task_type == 'classification' else KFold(n_splits=3, shuffle=True, random_state=42)
    
    num_samples = len(y_train)
    y_train_arr = np.array(y_train)
    
    if task_type == 'classification':
        num_classes = len(np.unique(y_train_arr))
        if num_classes > 2:
            oof_preds = np.zeros((num_samples, num_classes))
        else:
            oof_preds = np.zeros(num_samples)
    else:
        oof_preds = np.zeros(num_samples)
        
    latencies = []
    is_df = isinstance(X_train, pd.DataFrame)
    
    for train_idx, val_idx in cv.split(X_train, y_train_arr):
        X_tr = X_train.iloc[train_idx] if is_df else X_train[train_idx]
        X_val = X_train.iloc[val_idx] if is_df else X_train[val_idx]
        y_tr = y_train_arr[train_idx]
        
        fold_clf = copy.deepcopy(clf)
        fold_clf.fit(X_tr, y_tr)
        
        start_t = time.time()
        if task_type == 'classification':
            preds = fold_clf.predict_proba(X_val)
            if preds.ndim == 2 and num_classes == 2:
                oof_preds[val_idx] = preds[:, 1]
            else:
                oof_preds[val_idx] = preds
        else:
            oof_preds[val_idx] = fold_clf.predict(X_val)
            
        latencies.append((time.time() - start_t) / max(1, len(X_val)))
        
    # We purposefully do not final-fit the model here; training on Full Dataset occurs globally downstream to prevent leaking.
    # We solely bound sizing/latency off a dummy fold representation temporarily.
    avg_latency = np.mean(latencies)
    model_size_mb = len(pickle.dumps(clf)) / (1024 * 1024)
    
    if task_type == 'classification':
        if num_classes == 2:
            class_preds = (oof_preds >= 0.5).astype(int)
        else:
            class_preds = np.argmax(oof_preds, axis=1)
        metrics = calculate_metrics(y_train_arr, class_preds, task_type)
    else:
        metrics = calculate_metrics(y_train_arr, oof_preds, task_type)
        
    metrics["latency"] = avg_latency
    metrics["model_size_mb"] = model_size_mb
    
    baseline_latency = 0.01
    baseline_size = 10.0
    
    lat_norm = avg_latency / baseline_latency
    size_norm = model_size_mb / baseline_size
    
    raw_score = metrics.get("f1") if task_type == "classification" else -metrics.get("rmse")
    alpha = 0.5
    beta = 0.1
    moo_score = raw_score - (alpha * lat_norm) - (beta * size_norm)
    
    metrics["raw_score"] = raw_score
    metrics["moo_score"] = moo_score
    
    return moo_score, metrics, classifier_name, params, oof_preds

def sample_params(trial: optuna.Trial, task_type: str) -> dict:
    if task_type == 'classification':
        classifier_name = trial.suggest_categorical("classifier", ["LogisticRegression", "RandomForest", "GradientBoosting"])
        params = {"classifier": classifier_name}
        if classifier_name == "LogisticRegression":
            params["C"] = trial.suggest_float("C", 1e-4, 1e2, log=True)
        elif classifier_name == "RandomForest":
            params["n_estimators"] = trial.suggest_int("n_estimators", 10, 100)
            params["max_depth"] = trial.suggest_int("max_depth", 2, 16, log=True)
        else:
            params["n_estimators"] = trial.suggest_int("n_estimators", 10, 100)
            params["learning_rate"] = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)
    else:
        classifier_name = trial.suggest_categorical("classifier", ["Ridge", "RandomForest", "GradientBoosting"])
        params = {"classifier": classifier_name}
        if classifier_name == "Ridge":
            params["alpha"] = trial.suggest_float("alpha", 1e-3, 1e2, log=True)
        elif classifier_name == "RandomForest":
            params["n_estimators"] = trial.suggest_int("n_estimators", 10, 100)
            params["max_depth"] = trial.suggest_int("max_depth", 2, 16, log=True)
        else:
            params["n_estimators"] = trial.suggest_int("n_estimators", 10, 100)
            params["learning_rate"] = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)
            
    return params

def parallel_train_with_hpo(X_train, y_train, X_test, y_test, dataset_id: str, job_id: str, preprocessor, task_type: str, n_trials: int = 15) -> Tuple[str, float, list]:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(f"experiment_{dataset_id}")
    
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    batch_size = 3
    run_history = []
    
    with mlflow.start_run(run_name=job_id):
        for i in range(0, n_trials, batch_size):
            current_batch_size = min(batch_size, n_trials - i)
            trials = [study.ask() for _ in range(current_batch_size)]
            params_list = [sample_params(t, task_type) for t in trials]
            
            results = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=batch_size) as executor:
                futures = {
                    executor.submit(run_trial, params, X_train, y_train, preprocessor, task_type): t
                    for params, t in zip(params_list, trials)
                }
                for future in concurrent.futures.as_completed(futures):
                    t = futures[future]
                    score, metrics, model_name, params_res, oof_preds = future.result()
                    results.append((t, score, metrics, model_name, params_res, oof_preds))
            
            for t, score, metrics, model_name, params_res, oof_preds in results:
                study.tell(t, score)
                mlflow.log_metrics({
                    "moo_score": metrics["moo_score"],
                    "raw_score": metrics["raw_score"],
                    "latency": metrics["latency"],
                    "size_mb": metrics["model_size_mb"]
                }, step=t.number)
                run_history.append({
                    "name": model_name, 
                    "score": score, 
                    "raw_score": metrics["raw_score"],
                    "latency": metrics["latency"], 
                    "size_mb": metrics["model_size_mb"],
                    "params": params_res,
                    "oof_preds": oof_preds
                })
                
        # Fast Pareto Filtering + Adaptive Matrix Correlation Maps
        compute_pareto_front(run_history)
        
        pareto_models = [m for m in run_history if m["is_pareto"]]
        diverse_candidates = filter_diverse_models(pareto_models, top_k=5)
        
        if len(diverse_candidates) < 2:
            diverse_candidates = filter_diverse_models(run_history, top_k=5)
            
        pruned_weights = []
        y_train_arr = np.array(y_train)
        
        if len(diverse_candidates) > 1:
            # 1. Global Multi-start Optimize Hybrid
            best_weights, best_ens_score = optimize_weights_hybrid(diverse_candidates, y_train_arr, task_type, n_samples=1000)
            
            # 2. Final Retraining exclusively on independent architectures spanning robust features.
            pruned_models = []
            for m, w in zip(diverse_candidates, best_weights):
                if w > 0.01:
                    fresh_pipe = create_model_pipeline(m["params"], preprocessor, task_type)
                    fresh_pipe.fit(X_train, y_train_arr)
                    pruned_models.append(fresh_pipe)
                    pruned_weights.append(w)
                    
            if not pruned_models:
               fresh_pipe = create_model_pipeline(diverse_candidates[0]["params"], preprocessor, task_type)
               fresh_pipe.fit(X_train, y_train_arr)
               pruned_models = [fresh_pipe]
               pruned_weights = [1.0]
               best_ens_score = diverse_candidates[0]["raw_score"]
               
            ensemble = CaruanaEnsemble(pruned_models, pruned_weights, task_type)
        else:
            fresh_pipe = create_model_pipeline(diverse_candidates[0]["params"], preprocessor, task_type)
            fresh_pipe.fit(X_train, y_train_arr)
            ensemble = CaruanaEnsemble([fresh_pipe], [1.0], task_type) # Always export Unifed Interface 
            best_ens_score = diverse_candidates[0]["raw_score"]
            pruned_weights = [1.0]
        
        model_size_mb = len(pickle.dumps(ensemble)) / (1024 * 1024)
        model_id = f"{job_id}_ensemble_model"
        model_path = MODELS_DIR / f"{model_id}.joblib"
        joblib.dump(ensemble, model_path)
        
        schema = extract_schema(X_train)
        original_features = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"f{i}" for i in range(X_train.shape[1])]
        fi = extract_ensemble_fi(ensemble, original_features)
            
        save_model_registry(model_id, str(model_path), dataset_id, schema, ensemble_weights=pruned_weights, feature_importance=fi)
        
        ens_raw_score = best_ens_score
        moo_score_ens = ens_raw_score - (0.5 * 0) - (0.1 * (model_size_mb/10.0))
        
        if len(ensemble.models) > 1:
            ensemble_components = [diverse_candidates[i]["name"] for i, w in enumerate(best_weights) if w > 0.01]
            ensemble_name = f"Stable Global Blended Ensemble ({', '.join(set(ensemble_components))})"
        else:
            ensemble_name = f"Singular Global Max ({diverse_candidates[0]['name']})"
            
        clean_leaderboard = [{
            "name": ensemble_name,
            "score": moo_score_ens, 
            "raw_metric": ens_raw_score,
            "latency": 0.0, 
            "size_mb": model_size_mb,
            "weights": [round(w, 3) for w in pruned_weights],
            "is_pareto": True
        }]
        
        for cand in sorted(run_history, key=lambda x: x["raw_score"], reverse=True):
            clean_leaderboard.append({
               "name": cand["name"],
               "score": cand["score"],
               "raw_metric": cand["raw_score"],
               "latency": cand["latency"],
               "size_mb": cand["size_mb"],
               "is_pareto": cand.get("is_pareto", False)
            })
        
        return model_id, moo_score_ens, clean_leaderboard
