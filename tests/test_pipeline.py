"""Tests for data validation, the model and drift detection."""

import numpy as np

from student_perf.config import feature_columns, load_params
from student_perf.data.generate_synthetic import generate
from student_perf.data.validate import run_expectations
from student_perf.features import build_model
from student_perf.monitoring.drift import detect_drift

PARAMS = load_params()


def test_synthetic_data_passes_validation():
    results = run_expectations(generate(n=200))
    assert all(r["success"] for r in results)


def test_validation_catches_bad_data():
    df = generate(n=200)
    df.loc[0, "G3"] = 35          # impossible grade
    df.loc[1, "age"] = None       # missing value
    failed = [r["expectation"] for r in run_expectations(df) if not r["success"]]
    assert "expect_G3_between_0_20" in failed
    assert "expect_no_null_values" in failed


def test_model_trains_and_predicts_valid_range():
    df = generate(n=300)
    numeric, categorical = feature_columns(PARAMS)
    model = build_model("ridge", {"alpha": 1.0}, numeric, categorical)
    model.fit(df[numeric + categorical], df["G3"])
    pred = model.predict(df[numeric + categorical].head(20))
    assert pred.shape == (20,)
    assert np.all(np.isfinite(pred))


def test_model_learns_something():
    """A trained model must beat always guessing the average grade."""
    train, test = generate(n=400, seed=1), generate(n=150, seed=2)
    numeric, categorical = feature_columns(PARAMS)
    cols = numeric + categorical
    model = build_model("ridge", {"alpha": 1.0}, numeric, categorical).fit(train[cols], train["G3"])
    model_mae = np.mean(np.abs(model.predict(test[cols]) - test["G3"]))
    baseline_mae = np.mean(np.abs(train["G3"].mean() - test["G3"]))
    assert model_mae < baseline_mae


def test_no_drift_on_similar_data():
    result = detect_drift(generate(n=300, seed=1), generate(n=300, seed=2), PARAMS)
    assert not result["dataset_drift"]


def test_drift_detected_on_changed_data():
    ref = generate(n=300, seed=1)
    cur = generate(n=300, seed=2)
    cur["absences"] += 15
    cur["studytime"] = 1
    cur["failures"] = 3
    cur["G1"] = np.clip(cur["G1"] - 6, 0, 20)
    cur["G2"] = np.clip(cur["G2"] - 6, 0, 20)
    cur["internet"] = "no"
    cur["higher"] = "no"
    cur["goout"] = 5
    result = detect_drift(ref, cur, PARAMS)
    assert result["dataset_drift"]
    assert "absences" in result["drifted_columns"]


def test_predictor_risk_levels(tmp_path):
    import joblib

    from student_perf.api.predictor import Predictor

    df = generate(n=300)
    numeric, categorical = feature_columns(PARAMS)
    cols = numeric + categorical
    model = build_model("ridge", {"alpha": 1.0}, numeric, categorical).fit(df[cols], df["G3"])
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": cols, "model_name": "ridge", "params": {}}, path)

    predictor = Predictor(path)
    out = predictor.predict(df.iloc[0].to_dict())
    assert 0 <= out["predicted_grade"] <= 20
    assert out["risk_level"] in {"low", "medium", "high"}
    assert out["pass_prediction"] == (out["predicted_grade"] >= 10)


def test_predictor_rejects_missing_grades(tmp_path):
    import joblib
    import pytest

    from student_perf.api.predictor import Predictor

    df = generate(n=200)
    numeric, categorical = feature_columns(PARAMS)
    cols = numeric + categorical
    model = build_model("ridge", {}, numeric, categorical).fit(df[cols], df["G3"])
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": cols, "model_name": "ridge", "params": {}}, path)

    student = df.iloc[0].to_dict()
    student[cols[0]] = None
    with pytest.raises(ValueError):
        Predictor(path).predict(student)
