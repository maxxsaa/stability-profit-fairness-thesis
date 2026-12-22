#!/usr/bin/env python3
"""Build the filtered analysis dataset and write summary counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import build_analysis_frame, save_analysis_frame  # noqa: E402
from src.windows import WINDOWS  # noqa: E402


def main() -> int:
    print("Building analysis frame…")
    df = build_analysis_frame()
    path = save_analysis_frame(df)
    print(f"Saved {len(df):,} rows → {path}")

    summary = {
        "n_rows": int(len(df)),
        "default_12m_rate": float(df["default_12m"].mean()),
        "gender_counts": df["Gender"].value_counts().to_dict(),
        "windows": {},
    }
    for name in WINDOWS:
        mask = df[f"is_{name}"]
        summary["windows"][name] = {
            "n": int(mask.sum()),
            "default_12m_rate": float(df.loc[mask, "default_12m"].mean()) if mask.any() else None,
            "mean_amount": float(df.loc[mask, "Amount"].mean()) if mask.any() else None,
        }
        print(
            f"  {name:6s} n={mask.sum():6,}  "
            f"default_12m={summary['windows'][name]['default_12m_rate']:.3f}"
        )

    out_json = config.ANALYSIS_DIR / "analysis_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))
    print(f"Wrote {out_json}")
    print(
        "Defaults: "
        f"attribute={config.PRIMARY_ATTRIBUTE}, "
        f"fairness={config.PRIMARY_FAIRNESS_METRIC}, "
        f"profit={config.PRIMARY_PROFIT_METRIC}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
