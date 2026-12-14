# Student Performance Prediction — MLOps Project

**Course:** MLOps and AI Systems Engineering · **Student:** Hamza Awad · Atlas University

Predicts a student's **final grade (G3, 0–20)** and whether they will **pass (G3 ≥ 10)**, and
wraps the model in a full MLOps pipeline: setup → data → model → deploy → monitor.

> "A model without a pipeline is a science experiment. A model with a pipeline is a product."

## Dataset
[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)
(Cortez & Silva, 2008): 395 students, 30 features (study time, failures, absences,
family background, etc.) and grades G1, G2, G3.
If the download fails, the pipeline generates synthetic data with the same schema.

## Architecture

```
 UCI data ──► download ──► validate ──► prepare ──► train (Optuna + MLflow) ──► Model Registry
                 │            │            │               │
                 └────────────┴── DVC versions data & pipeline ┘
                                                                     │
 GitHub Actions CI/CD: lint → test → train → build Docker image ◄────┘
                                                                     │
 Client ──► FastAPI /predict (Docker) ──► prediction log ──► Evidently drift check
                 │                                                   │
                 └── /metrics ──► Prometheus ──► Grafana       drift? ──► auto-retrain
```

## Project structure
```
src/student_perf/
  config.py              settings from params.yaml
  data/download.py       get raw data
  data/validate.py       data quality rules (Great Expectations style)
  data/prepare.py        train/test split
  features.py            preprocessing + model definitions
  train.py               Optuna tuning, MLflow tracking, model registry
  api/                   FastAPI service (main.py, schemas.py, predictor.py)
  monitoring/drift.py    data drift detection (KS / chi-squared, Evidently)
  monitoring/retrain.py  auto-retrain loop
tests/                   pytest tests
params.yaml              all parameters in one place
dvc.yaml                 reproducible pipeline
Dockerfile               multi-stage image
docker-compose.yml       API + MLflow + Prometheus + Grafana
.github/workflows/       CI/CD and scheduled retraining
```

## How to run
```bash
# 1. install
pip install poetry
poetry install --with dev,ml
pre-commit install

# 2. run the pipeline (or simply: dvc repro)
poetry run python -m student_perf.data.download
poetry run python -m student_perf.data.validate
poetry run python -m student_perf.data.prepare
poetry run python -m student_perf.train

# 3. tests
poetry run pytest

# 4. serve the model
poetry run uvicorn student_perf.api.main:app --reload     # http://localhost:8000/docs
#    or everything at once:
docker compose up --build

# 5. monitoring
poetry run mlflow ui                                       # experiments
poetry run python -m student_perf.monitoring.drift data/production/predictions.csv
```

## Results (first run, synthetic data)
| Metric | Value |
|---|---|
| Best model | Ridge regression |
| MAE (grade points) | 0.95 |
| R² | 0.85 |
| Pass/fail accuracy | 87% |

Numbers will change on the real UCI data. Set `use_period_grades: false` in
`params.yaml` for "early warning" mode (predict before any exam).
