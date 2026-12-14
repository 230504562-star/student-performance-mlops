"""Deploy stage: the model as a web service (FastAPI).

Endpoints:
  GET  /         -> simple web page to try the model
  GET  /health   -> is the service alive?
  POST /predict  -> send one student's data, get the predicted grade
  GET  /metrics  -> numbers for Prometheus (requests, latency, predictions)

Run locally:  uvicorn student_perf.api.main:app --reload
Then open:    http://localhost:8000/docs
"""

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from student_perf.api.predictor import Predictor
from student_perf.api.schemas import Prediction, StudentFeatures
from student_perf.config import ROOT

app = FastAPI(title="Student Performance Prediction API", version="0.1.0")

REQUESTS = Counter("prediction_requests_total", "Number of prediction requests", ["status"])
LATENCY = Histogram("prediction_latency_seconds", "Time to make one prediction")
GRADES = Histogram("predicted_grade", "Distribution of predicted grades", buckets=range(0, 21, 2))
AT_RISK = Counter("at_risk_predictions_total", "Students predicted to fail")

# Every request is logged; the monitoring job compares this with training data
PREDICTION_LOG = ROOT / "data" / "production" / "predictions.csv"

predictor: Optional[Predictor] = None


@app.on_event("startup")
def load_model() -> None:
    global predictor
    predictor = Predictor()


def log_request(features: dict, result: dict) -> None:
    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), **features,
           "predicted_grade": result["predicted_grade"]}
    new_file = not PREDICTION_LOG.exists()
    with open(PREDICTION_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(row)


HOME_PAGE = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    """A simple page for demos: fill in a student, press Predict."""
    return HOME_PAGE.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": predictor is not None}


@app.post("/predict", response_model=Prediction)
def predict(student: StudentFeatures) -> Prediction:
    start = time.perf_counter()
    try:
        result = predictor.predict(student.model_dump())
    except ValueError as exc:
        REQUESTS.labels(status="error").inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    LATENCY.observe(time.perf_counter() - start)
    REQUESTS.labels(status="ok").inc()
    GRADES.observe(result["predicted_grade"])
    if not result["pass_prediction"]:
        AT_RISK.inc()
    log_request(student.model_dump(), result)
    return Prediction(**result)


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
