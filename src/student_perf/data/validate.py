"""Stage 2: data validation ("expectations" about the data).

The same idea as Great Expectations: write rules the data MUST follow,
and stop the pipeline if any rule fails. Bad data never reaches the model.

Run:  python -m student_perf.data.validate
"""

import json
import sys

import pandas as pd

from student_perf.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ROOT, load_params

# column -> (min, max) allowed values, from the UCI dataset description
RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4),
    "studytime": (1, 4), "failures": (0, 4), "famrel": (1, 5),
    "freetime": (1, 5), "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5),
    "health": (1, 5), "absences": (0, 93), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}
REQUIRED = NUMERIC_FEATURES + ["G1", "G2", "G3"] + CATEGORICAL_FEATURES


def run_expectations(df: pd.DataFrame) -> list[dict]:
    results = []

    def expect(name: str, ok: bool, detail: str = "") -> None:
        results.append({"expectation": name, "success": bool(ok), "detail": detail})

    missing = [c for c in REQUIRED if c not in df.columns]
    expect("expect_columns_to_exist", not missing, f"missing={missing}")
    if missing:
        return results

    expect("expect_row_count_at_least_100", len(df) >= 100, f"rows={len(df)}")
    nulls = int(df[REQUIRED].isna().sum().sum())
    expect("expect_no_null_values", nulls == 0, f"nulls={nulls}")
    for col, (lo, hi) in RANGES.items():
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        expect(f"expect_{col}_between_{lo}_{hi}", bad == 0, f"out_of_range={bad}")
    for col in ["sex"]:
        bad = int((~df[col].isin(["F", "M"])).sum())
        expect("expect_sex_in_set_F_M", bad == 0, f"invalid={bad}")
    return results


def main() -> None:
    params = load_params()
    df = pd.read_csv(ROOT / params["data"]["raw_path"], sep=";")
    results = run_expectations(df)

    report = ROOT / "reports" / "validation.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(results, indent=2))

    failed = [r for r in results if not r["success"]]
    print(f"{len(results) - len(failed)}/{len(results)} expectations passed")
    if failed:
        for r in failed:
            print("FAILED:", r)
        sys.exit(1)  # stop the pipeline


if __name__ == "__main__":
    main()
