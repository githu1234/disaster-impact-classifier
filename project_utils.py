from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import MinMaxScaler


ROOT = Path(__file__).resolve().parent
TARGET = "is_major_disaster"
REQUIRED_COLUMNS = [
    "event_id",
    "disaster_type",
    "location",
    "latitude",
    "longitude",
    "date",
    "severity_level",
    "affected_population",
    "estimated_economic_loss_usd",
    "response_time_hours",
    "aid_provided",
    "infrastructure_damage_index",
    TARGET,
]


def load_params() -> dict[str, Any]:
    with (ROOT / "params.yaml").open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create deployment-time features using the same path as training."""
    features = frame.copy()
    features = features.drop(columns=["event_id", TARGET], errors="ignore")
    if "date" in features.columns:
        date_values = pd.to_datetime(features.pop("date"), errors="coerce")
        features["event_year"] = date_values.dt.year
        features["event_month"] = date_values.dt.month
        features["event_day_of_year"] = date_values.dt.dayofyear
    return features


def split_features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = frame[TARGET].astype(int)
    return engineer_features(frame), y


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # compatibility with scikit-learn versions before 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", encoder),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_pipeline(
    features: pd.DataFrame,
    estimator: Any,
    scaler_type: str = "standard",
) -> Pipeline:
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    return Pipeline(
        steps=[
            ("preprocessing", make_preprocessor(features)),
            ("scaler", scaler),
            ("model", estimator),
        ]
    )


def log_mlflow_run(
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
) -> None:
    """Log a run when MLflow is installed; reports remain available without it."""
    try:
        import mlflow
    except ImportError:
        return

    tracking_db = ROOT / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name):
        safe_params = {key: str(value)[:200] for key, value in params.items()}
        mlflow.log_params(safe_params)
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})

