import pandas as pd
import polars as pl
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
import joblib

def route_engine(filepath: str) -> pd.DataFrame:
    file_size_mb = Path(filepath).stat().st_size / (1024 * 1024)
    if file_size_mb > 50:
        try:
            df = pl.read_csv(filepath)
            return df.to_pandas()
        except:
            return pd.read_csv(filepath)
    else:
        return pd.read_csv(filepath)

def load_data(filepath: str) -> pd.DataFrame:
    try:
        return route_engine(filepath)
    except Exception:
        return pd.DataFrame()

def detect_task_type(y: pd.Series) -> str:
    if y.dtype == 'object' or y.dtype.name == 'category' or y.nunique() < 20:
        return 'classification'
    return 'regression'

def create_preprocessor(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
        
    return preprocessor

def encode_target(y: pd.Series, task_type: str):
    if task_type == 'classification':
        le = LabelEncoder()
        return le.fit_transform(y)
    return y.values

def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
