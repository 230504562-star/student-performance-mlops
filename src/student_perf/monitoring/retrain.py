"""Auto-retrain loop: check drift, and retrain the model if needed.

  1. run drift detection on new data
  2. if dataset drift -> add new labelled data, re-run prepare + train
  3. the new model is registered as a new version in MLflow

Scheduled by GitHub Actions (see .github/workflows/retrain.yml) or cron.

Run:  python -m student_perf.monitoring.retrain path/to/new_labelled_data.csv
"""

import sys

import pandas as pd

from student_perf.config import ROOT, load_params
from student_perf.data import prepare, validate
from student_perf.monitoring.drift import detect_drift
from student_perf import train


def main() -> None:
    params = load_params()
    new_path = sys.argv[1]
    reference = pd.read_csv(ROOT / params["data"]["reference_path"])
    new = pd.read_csv(new_path)

    result = detect_drift(reference, new, params)
    print(f"Drift share {result['drifted_share']} (threshold {params['monitoring']['drift_threshold']})")
    if not result["dataset_drift"]:
        print("No significant drift -> keeping current model.")
        return
    if "G3" not in new:
        print("Drift detected, but new data has no labels (G3) yet -> alert only.")
        return

    print("Drift detected -> retraining with old + new data")
    raw_path = ROOT / params["data"]["raw_path"]
    old = pd.read_csv(raw_path, sep=";")
    combined = pd.concat([old, new[old.columns]], ignore_index=True)
    combined.to_csv(raw_path, sep=";", index=False)

    sys.argv = sys.argv[:1]
    validate.main()
    prepare.main()
    train.main()
    print("Retraining finished. (Remember: dvc add / dvc push to version the new data.)")


if __name__ == "__main__":
    main()
