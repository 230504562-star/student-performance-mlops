"""Stage 1 of the data pipeline: get the raw data.

Downloads the real UCI Student Performance dataset (Cortez & Silva, 2008).
If there is no internet, it falls back to a synthetic dataset with the
same columns so the pipeline can still run end to end.

Run:  python -m student_perf.data.download
"""

import io
import urllib.request
import zipfile
from pathlib import Path

from student_perf.config import ROOT, load_params
from student_perf.data.generate_synthetic import generate

UCI_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"


def download_uci(dest: Path) -> bool:
    try:
        with urllib.request.urlopen(UCI_URL, timeout=30) as resp:
            outer = zipfile.ZipFile(io.BytesIO(resp.read()))
        # The UCI archive contains another zip (student.zip) with the CSVs
        inner_name = next(n for n in outer.namelist() if n.endswith(".zip"))
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
        dest.write_bytes(inner.read("student-mat.csv"))
        return True
    except Exception as exc:  # noqa: BLE001 - any failure -> fallback
        print(f"Could not download UCI data ({exc}).")
        return False


def main() -> None:
    params = load_params()
    dest = ROOT / params["data"]["raw_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if download_uci(dest):
        print(f"Downloaded real UCI data -> {dest}")
    else:
        df = generate(n=395, seed=params["data"]["random_state"])
        df.to_csv(dest, sep=";", index=False)
        print(f"Wrote SYNTHETIC data (same schema) -> {dest}")


if __name__ == "__main__":
    main()
