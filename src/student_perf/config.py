"""Loads params.yaml so every stage reads the same settings."""

from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]

# Columns of the UCI Student Performance dataset (student-mat.csv)
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
PERIOD_GRADES = ["G1", "G2"]
CATEGORICAL_FEATURES = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]
TARGET = "G3"


def load_params(path: Optional[Path] = None) -> dict:
    path = path or ROOT / "params.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def feature_columns(params: dict) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature lists for the current settings."""
    numeric = list(NUMERIC_FEATURES)
    if params["data"]["use_period_grades"]:
        numeric += PERIOD_GRADES
    return numeric, list(CATEGORICAL_FEATURES)
