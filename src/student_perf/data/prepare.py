"""Stage 3: split data into train / test sets (fixed seed = reproducible).

The training set is also saved as the "reference" data for drift monitoring.

Run:  python -m student_perf.data.prepare
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from student_perf.config import ROOT, load_params


def main() -> None:
    params = load_params()
    d = params["data"]
    df = pd.read_csv(ROOT / d["raw_path"], sep=";")

    # stratify on pass/fail so both sets have similar pass rates
    passed = (df["G3"] >= params["model"]["pass_threshold"]).astype(int)
    train, test = train_test_split(
        df, test_size=d["test_size"], random_state=d["random_state"], stratify=passed
    )

    out = ROOT / d["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    train.to_csv(ROOT / d["reference_path"], index=False)
    print(f"train={len(train)} rows, test={len(test)} rows -> {out}")


if __name__ == "__main__":
    main()
