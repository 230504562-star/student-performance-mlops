"""Loads the trained model and turns one student's data into a prediction.

Kept separate from the web code so it can be tested on its own.
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from student_perf.config import ROOT, load_params


class Predictor:
    def __init__(self, model_path: Optional[Path] = None):
        params = load_params()
        self.threshold = params["model"]["pass_threshold"]
        bundle = joblib.load(model_path or ROOT / params["model"]["output_path"])
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.version = f"{bundle['model_name']}"

    def predict(self, student: dict) -> dict:
        missing = [f for f in self.features if student.get(f) is None]
        if missing:
            raise ValueError(f"missing features for this model: {missing}")
        X = pd.DataFrame([{f: student[f] for f in self.features}])
        grade = float(np.clip(self.model.predict(X)[0], 0, 20))
        if grade >= self.threshold + 2:
            risk = "low"
        elif grade >= self.threshold:
            risk = "medium"
        else:
            risk = "high"
        return {
            "predicted_grade": round(grade, 2),
            "pass_prediction": grade >= self.threshold,
            "risk_level": risk,
            "model_version": self.version,
        }
