"""Feature engineering: turns raw columns into numbers the model understands.

- Numeric columns  -> scaled (StandardScaler)
- Text categories  -> one-hot encoded ("yes"/"no" -> 1/0 columns)

It is wrapped in a scikit-learn Pipeline, so the SAME preprocessing is
applied in training and in the API (no training/serving mismatch).
"""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


def build_model(name: str, hp: dict, numeric: list[str], categorical: list[str]) -> Pipeline:
    if name == "ridge":
        reg = Ridge(alpha=hp.get("alpha", 1.0))
    elif name == "random_forest":
        reg = RandomForestRegressor(
            n_estimators=hp.get("n_estimators", 200),
            max_depth=hp.get("max_depth"),
            min_samples_leaf=hp.get("min_samples_leaf", 1),
            random_state=42, n_jobs=-1,
        )
    elif name == "gradient_boosting":
        reg = GradientBoostingRegressor(
            n_estimators=hp.get("n_estimators", 200),
            learning_rate=hp.get("learning_rate", 0.05),
            max_depth=hp.get("max_depth", 3),
            random_state=42,
        )
    else:
        raise ValueError(f"unknown model {name}")
    return Pipeline([("prep", build_preprocessor(numeric, categorical)), ("model", reg)])
