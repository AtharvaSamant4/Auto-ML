from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
import numpy as np

def calculate_metrics(y_true, y_pred, task_type: str) -> dict:
    """Calculate specified evaluation metrics depending on task."""
    if task_type == "classification":
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted')
        return {"accuracy": acc, "f1": f1}
    else:
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return {"rmse": rmse}
