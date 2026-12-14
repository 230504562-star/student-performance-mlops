"""Synthetic data with the same schema as the UCI dataset.

Used only as a fallback (no internet) and for tests. Relationships are
made realistic: more study time / fewer failures / fewer absences -> higher grades.
"""

import numpy as np
import pandas as pd


def generate(n: int = 395, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yn = lambda p: rng.choice(["yes", "no"], n, p=[p, 1 - p])  # noqa: E731

    df = pd.DataFrame({
        "school": rng.choice(["GP", "MS"], n, p=[0.88, 0.12]),
        "sex": rng.choice(["F", "M"], n),
        "age": rng.choice(range(15, 23), n, p=[.2, .27, .25, .21, .06, .005, .003, .002]),
        "address": rng.choice(["U", "R"], n, p=[0.78, 0.22]),
        "famsize": rng.choice(["GT3", "LE3"], n, p=[0.71, 0.29]),
        "Pstatus": rng.choice(["T", "A"], n, p=[0.9, 0.1]),
        "Medu": rng.integers(0, 5, n),
        "Fedu": rng.integers(0, 5, n),
        "Mjob": rng.choice(["teacher", "health", "services", "at_home", "other"], n),
        "Fjob": rng.choice(["teacher", "health", "services", "at_home", "other"], n),
        "reason": rng.choice(["home", "reputation", "course", "other"], n),
        "guardian": rng.choice(["mother", "father", "other"], n, p=[.69, .23, .08]),
        "traveltime": rng.choice([1, 2, 3, 4], n, p=[.65, .27, .06, .02]),
        "studytime": rng.choice([1, 2, 3, 4], n, p=[.27, .5, .16, .07]),
        "failures": rng.choice([0, 1, 2, 3], n, p=[.79, .13, .04, .04]),
        "schoolsup": yn(0.13), "famsup": yn(0.61), "paid": yn(0.46),
        "activities": yn(0.51), "nursery": yn(0.79), "higher": yn(0.95),
        "internet": yn(0.83), "romantic": yn(0.33),
        "famrel": rng.choice([1, 2, 3, 4, 5], n, p=[.02, .05, .17, .49, .27]),
        "freetime": rng.integers(1, 6, n),
        "goout": rng.integers(1, 6, n),
        "Dalc": rng.choice([1, 2, 3, 4, 5], n, p=[.7, .19, .07, .02, .02]),
        "Walc": rng.integers(1, 6, n),
        "health": rng.integers(1, 6, n),
        "absences": np.clip(rng.poisson(5, n) + rng.integers(0, 4, n), 0, 75),
    })

    ability = (
        10.5 + 0.8 * df["studytime"] - 1.8 * df["failures"]
        - 0.08 * df["absences"] + 0.3 * df["Medu"] - 0.3 * df["goout"]
        + 1.2 * (df["higher"] == "yes") - 0.25 * df["Dalc"]
        + rng.normal(0, 2.2, n)
    )
    g1 = np.clip(np.round(ability + rng.normal(0, 1.2, n)), 0, 20)
    g2 = np.clip(np.round(0.6 * g1 + 0.4 * ability + rng.normal(0, 1.0, n)), 0, 20)
    g3 = np.clip(np.round(0.2 * g1 + 0.7 * g2 + 0.1 * ability + rng.normal(0, 1.0, n)), 0, 20)
    df["G1"], df["G2"], df["G3"] = g1.astype(int), g2.astype(int), g3.astype(int)
    return df
