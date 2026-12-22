#!/usr/bin/env python3
"""How much does the cost of fairness depend on the profit objective?

The primary objective is expected profit per kept loan with an 8% margin. With
that objective the lender's best cutoff keeps as few loans as the 50% floor
allows, so the fairness constraint acts by moving the cutoff along the floor or
above it. This script re-runs the same search under alternative objectives:

  per_kept   m = 0.08 (primary), 0.16, 0.25, 0.35
  per_book   total expected profit of kept loans / all applicants, same margins
  interest   per_book with each loan's own interest rate as the margin
             (gross of funding and servicing costs, so an upper bound)
  realised   per_kept and per_book with realised default instead of the score

Groups: women vs men (recorded gender; training and the sparse out-of-time part
are flagged as noisy) and under-25 vs 25+. Frozen xgboost scores, window cutoffs.
Writes cof_objective_robustness.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.group_gaps import cost_of_fairness, keep_matrix, loan_utility  # noqa: E402
from src.evaluation.score_frames import load_window  # noqa: E402

MODEL = "xgboost"
MARGINS = (0.08, 0.16, 0.25, 0.35)
TARGETS = {"gender": (0.02, 0.05), "young": (0.05, 0.10)}


def periods() -> dict[str, pd.DataFrame]:
    oot = load_window(MODEL, "oot")
    return {
        "train": load_window(MODEL, "train"),
        "oot": oot,
        "oot_clean": oot[oot["clean"]].reset_index(drop=True),
        "covid": load_window(MODEL, "covid"),
    }


def variants(df: pd.DataFrame) -> list[tuple[str, str, float | str, np.ndarray]]:
    p = df["p"].to_numpy()
    y = df["y"].to_numpy()
    a = df["amount"].to_numpy()
    out = []
    for m in MARGINS:
        out.append(("per_kept", "expected", m, loan_utility(p, a, margin=m)))
        out.append(("per_book", "expected", m, loan_utility(p, a, margin=m)))
    rate = np.nan_to_num(df["interest"].to_numpy() / 100.0, nan=config.UTILITY_MARGIN_RATE)
    out.append(("per_book", "expected", "interest", loan_utility(p, a, margin=rate)))
    out.append(("per_kept", "expected", "interest", loan_utility(p, a, margin=rate)))
    out.append(("per_kept", "realised", config.UTILITY_MARGIN_RATE, loan_utility(y, a)))
    out.append(("per_book", "realised", config.UTILITY_MARGIN_RATE, loan_utility(y, a)))
    return out


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"
    rows = []
    for window, df in periods().items():
        keep = keep_matrix(df["p"].to_numpy())
        y = df["y"].to_numpy()
        groups = {
            "gender": (df["female"].to_numpy(), df["male"].to_numpy()),
            "young": (df["young"].to_numpy(), ~df["young"].to_numpy()),
        }
        for objective, outcome, margin, u in variants(df):
            for attr, (a_mask, b_mask) in groups.items():
                for target in TARGETS[attr]:
                    c = cost_of_fairness(keep, y, u, a_mask, b_mask, target=target, floor=0.50, objective=objective)
                    rows.append(
                        {
                            "window": window,
                            "attribute": attr,
                            "gender_recording": "clean" if window in ("oot_clean", "covid") else "sparse",
                            "objective": objective,
                            "outcome": outcome,
                            "margin": margin,
                            "target": target,
                            **c,
                            "cost_pct_of_best": 100 * c["cost"] / abs(c["best_value"])
                            if c["feasible"] and c["best_value"] not in (0.0,)
                            else float("nan"),
                        }
                    )
    out = pd.DataFrame(rows)
    out.to_csv(analysis / "cof_objective_robustness.csv", index=False)
    out.to_csv(thesis / "table19_cof_objective_robustness.csv", index=False)
    show = out[(out["target"].isin([0.05])) & (out["window"].isin(["oot_clean", "covid", "train"]))]
    print(
        show[["window", "attribute", "objective", "outcome", "margin", "best_keep", "best_value", "fair_keep", "cost", "cost_pct_of_best"]]
        .round(3)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
