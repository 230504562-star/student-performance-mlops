"""Stage 4: train, tune, track and register the model.

- Optuna  : tries many model types / hyperparameters, keeps the best
- MLflow  : records every experiment (params, metrics, model file)
- Registry: the best model is registered as a new version in MLflow

If MLflow / Optuna are not installed it still works (small grid search,
results saved to reports/metrics.json) - handy for quick local runs.

Run:  python -m student_perf.train
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

from student_perf.config import ROOT, TARGET, feature_columns, load_params
from student_perf.features import build_model

try:
    import mlflow
    import mlflow.sklearn
except ImportError:
    mlflow = None
try:
    import optuna
except ImportError:
    optuna = None


def evaluate(model, X: pd.DataFrame, y: pd.Series, threshold: int) -> dict:
    pred = np.clip(model.predict(X), 0, 20)
    y_pass, p_pass = (y >= threshold).astype(int), (pred >= threshold).astype(int)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2": float(r2_score(y, pred)),
        "pass_accuracy": float(accuracy_score(y_pass, p_pass)),
        "pass_f1": float(f1_score(y_pass, p_pass)),
    }


def cv_mae(name, hp, X, y, numeric, categorical) -> float:
    model = build_model(name, hp, numeric, categorical)
    scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
    return float(-scores.mean())


def tune(X, y, numeric, categorical, n_trials: int) -> tuple[str, dict, float]:
    if optuna is not None:
        def objective(trial):
            name = trial.suggest_categorical("model", ["ridge", "random_forest", "gradient_boosting"])
            if name == "ridge":
                hp = {"alpha": trial.suggest_float("alpha", 0.01, 100, log=True)}
            elif name == "random_forest":
                hp = {"n_estimators": trial.suggest_int("n_estimators", 100, 400),
                      "max_depth": trial.suggest_int("max_depth", 3, 15),
                      "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10)}
            else:
                hp = {"n_estimators": trial.suggest_int("n_estimators", 50, 400),
                      "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                      "max_depth": trial.suggest_int("max_depth", 2, 6)}
            return cv_mae(name, hp, X, y, numeric, categorical)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)
        best = dict(study.best_params)
        return best.pop("model"), best, study.best_value

    # Fallback: small manual grid
    grid = [("ridge", {"alpha": a}) for a in (0.1, 1, 10)]
    grid += [("random_forest", {"n_estimators": 300, "max_depth": d, "min_samples_leaf": 2}) for d in (5, 10)]
    grid += [("gradient_boosting", {"n_estimators": 200, "learning_rate": 0.05, "max_depth": d}) for d in (2, 3)]
    results = [(name, hp, cv_mae(name, hp, X, y, numeric, categorical)) for name, hp in grid]
    for name, hp, score in results:
        print(f"  {name:18s} {hp} -> CV MAE {score:.3f}")
    return min(results, key=lambda r: r[2])


def main() -> None:
    params = load_params()
    m, d = params["model"], params["data"]
    numeric, categorical = feature_columns(params)
    cols = numeric + categorical

    train = pd.read_csv(ROOT / d["processed_dir"] / "train.csv")
    test = pd.read_csv(ROOT / d["processed_dir"] / "test.csv")
    X_tr, y_tr, X_te, y_te = train[cols], train[TARGET], test[cols], test[TARGET]

    print("Tuning models...")
    name, hp, cv_score = tune(X_tr, y_tr, numeric, categorical, m["n_trials"])
    print(f"Best: {name} {hp} (CV MAE {cv_score:.3f})")

    model = build_model(name, hp, numeric, categorical).fit(X_tr, y_tr)
    metrics = evaluate(model, X_te, y_te, m["pass_threshold"])
    metrics["cv_mae"] = cv_score
    print("Test metrics:", json.dumps(metrics, indent=2))

    out = ROOT / m["output_path"]
    out.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": cols, "model_name": name, "params": hp}, out)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps({"model": name, "params": hp, **metrics}, indent=2)
    )

    if mlflow is not None:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"file:{ROOT / 'mlruns'}"))
        mlflow.set_experiment(m["experiment_name"])
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, **hp, "use_period_grades": d["use_period_grades"]})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                model, artifact_path="model", registered_model_name=m["registered_name"],
                input_example=X_te.head(2),
            )
        print(f"Logged to MLflow and registered as '{m['registered_name']}'")
    print(f"Saved model -> {out}")


if __name__ == "__main__":
    main()
