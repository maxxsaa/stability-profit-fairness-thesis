#!/usr/bin/env python3
"""Where does the gender gap move? EOd by quarter and by country, from committed scores.

Joins analysis_frame.parquet (dates, gender, country) to the per-window score files by
row order, asserts that y_true lines up, and recomputes the equal-opportunity
difference at the 50% keep floor inside each quarter instead of each window.

No model is refit: this is the thesis's own logistic score.

Writes the quarterly table under outputs/analysis/diagnostics/ and copies it
to thesis_tables/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

BASE = config.ANALYSIS_DIR
OUT = config.ANALYSIS_DIR / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
TABLE_CSV = config.ANALYSIS_DIR / "thesis_tables"


def eod(y: np.ndarray, score: np.ndarray, sens: np.ndarray, keep: float = 0.50):
    """Signed equal-opportunity difference: TPR(female) - TPR(male) among non-defaulters."""
    threshold = np.quantile(score, keep)
    accept = score <= threshold
    good = y == 0
    female = accept[good & (sens == 1)].mean()
    male = accept[good & (sens == 0)].mean()
    return female - male, accept.mean()


def main() -> None:
    frame = pd.read_parquet(BASE / "analysis_frame.parquet")
    frame["LoanDate"] = pd.to_datetime(frame["LoanDate"])

    parts = {
        "train": frame[frame["is_train"]].reset_index(drop=True),
        "oot": frame[frame["is_oot"]].reset_index(drop=True),
        "covid": frame[frame["is_covid"]].reset_index(drop=True),
    }

    rows = []
    for window, part in parts.items():
        scores = pd.read_parquet(BASE / "scores" / f"logistic__{window}.parquet")
        if len(scores) != len(part):
            raise RuntimeError(f"{window}: score rows {len(scores)} != frame rows {len(part)}")
        if not (scores["y_true"].to_numpy() == part["default_12m"].to_numpy()).all():
            raise RuntimeError(f"{window}: y_true does not align with the analysis frame")

        gap, acc = eod(part["default_12m"].to_numpy(), scores["y_score"].to_numpy(),
                       part["Gender"].to_numpy())
        print(f"{window:6s} n={len(part):>6,} EOd={gap:+.3f} accept={acc:.2f}")

        part = part.assign(score=scores["y_score"].to_numpy(),
                           y=scores["y_true"].to_numpy())
        part["q"] = part["LoanDate"].dt.to_period("Q")
        for quarter, sub in part.groupby("q"):
            if len(sub) < 500:
                continue
            gap, acc = eod(sub["y"].to_numpy(), sub["score"].to_numpy(),
                           sub["Gender"].to_numpy())
            known = sub["Gender"].isin([0, 1])
            rows.append({"window": window, "quarter": str(quarter), "n": len(sub),
                         "female_pct": round(sub.loc[known, "Gender"].eq(1).mean() * 100, 1),
                         "undefined_pct": round((~known).mean() * 100, 1),
                         "default_pct": round(sub["y"].mean() * 100, 1),
                         "eod": round(gap, 3), "accept": round(acc, 2)})

    table = pd.DataFrame(rows)
    print("\n=== EOd by quarter (50% keep floor) ===")
    print(table.to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "table_eod_by_quarter.csv", index=False)
    print(f"\nsaved {OUT / 'table_eod_by_quarter.csv'}")
    TABLE_CSV.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLE_CSV / "table12b_eod_by_quarter.csv", index=False)
    print(f"saved {TABLE_CSV / 'table12b_eod_by_quarter.csv'}")

    print("\n=== EOd by country ===")
    for window, part in parts.items():
        scores = pd.read_parquet(BASE / "scores" / f"logistic__{window}.parquet")
        part = part.assign(score=scores["y_score"].to_numpy(),
                           y=scores["y_true"].to_numpy())
        for country in ("EE", "FI", "ES"):
            sub = part[part["Country"] == country]
            if len(sub) < 500:
                continue
            gap, _ = eod(sub["y"].to_numpy(), sub["score"].to_numpy(),
                         sub["Gender"].to_numpy())
            female = sub.loc[sub["Gender"].isin([0, 1]), "Gender"].eq(1).mean()
            print(f"{window:6s} {country} n={len(sub):>6,} "
                  f"female={female * 100:4.1f}% EOd={gap:+.3f}")


if __name__ == "__main__":
    main()
