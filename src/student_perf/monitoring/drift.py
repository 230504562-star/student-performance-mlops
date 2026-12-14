"""Monitor stage: has the incoming data changed ("drifted")?

Compares new production data with the training (reference) data, column by
column, using statistical tests:
  - numeric columns     -> Kolmogorov-Smirnov test
  - categorical columns -> Chi-squared test
If p-value < 0.05 the column has drifted.

If Evidently is installed, it also writes a full HTML drift report.

Run:  python -m student_perf.monitoring.drift [path/to/new_data.csv]
"""

import json
import sys

import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from student_perf.config import ROOT, feature_columns, load_params


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, params: dict) -> dict:
    numeric, categorical = feature_columns(params)
    p_limit = params["monitoring"]["p_value"]
    columns = {}

    for col in numeric:
        if col in current:
            p = ks_2samp(reference[col], current[col]).pvalue
            columns[col] = {"test": "ks", "p_value": float(p), "drifted": bool(p < p_limit)}
    for col in categorical:
        if col in current:
            table = pd.concat(
                [reference[col].value_counts(), current[col].value_counts()], axis=1
            ).fillna(0)
            p = chi2_contingency(table.T.values)[1] if len(table) > 1 else 1.0
            columns[col] = {"test": "chi2", "p_value": float(p), "drifted": bool(p < p_limit)}

    share = sum(c["drifted"] for c in columns.values()) / max(len(columns), 1)
    return {
        "drifted_share": round(share, 3),
        "dataset_drift": share >= params["monitoring"]["drift_threshold"],
        "drifted_columns": [k for k, v in columns.items() if v["drifted"]],
        "columns": columns,
    }


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame) -> None:
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        return
    try:
        result = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
        result.save_html(str(ROOT / "reports" / "drift_report.html"))
        print("Evidently report -> reports/drift_report.html")
    except Exception as exc:  # noqa: BLE001 - report is optional
        print(f"Evidently report skipped: {exc}")


def main() -> dict:
    params = load_params()
    current_path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/production/predictions.csv"
    reference = pd.read_csv(ROOT / params["data"]["reference_path"])
    current = pd.read_csv(current_path)

    result = detect_drift(reference, current, params)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "drift.json").write_text(json.dumps(result, indent=2))
    evidently_report(reference, current)

    print(f"Drifted columns: {result['drifted_columns']}")
    print(f"Drift share = {result['drifted_share']}  ->  dataset drift: {result['dataset_drift']}")
    return result


if __name__ == "__main__":
    main()
