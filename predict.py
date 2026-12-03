from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from project_utils import ROOT, engineer_features


def load_model(model_path: str | Path | None = None):
    path = Path(model_path) if model_path else ROOT / "champion.joblib"
    return joblib.load(path)


def predict_event(event: dict[str, Any], model=None) -> dict[str, Any]:
    model = model or load_model()
    feature_frame = engineer_features(pd.DataFrame([event]))
    prediction = int(model.predict(feature_frame)[0])
    result: dict[str, Any] = {"is_major_disaster": prediction}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_frame)[0]
        class_ids = list(model.classes_)
        result["probability_major"] = float(probabilities[class_ids.index(1)])
    return result


def log_prediction(result: dict[str, Any]) -> None:
    """Append a minimal local prediction record without saving input fields."""
    log_path = ROOT / "logs/predictions.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["timestamp_utc", "predicted_class", "probability_major"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "predicted_class": int(result["is_major_disaster"]),
                "probability_major": result.get("probability_major", ""),
            }
        )

