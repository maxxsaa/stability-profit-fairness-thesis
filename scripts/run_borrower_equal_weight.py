#!/usr/bin/env python3
"""Equal-weight-per-borrower robustness check.

Borrower-cluster bootstrap handles dependence for inference, but not each
person's weight in the point estimates. This check gives each borrower total
weight 1 by setting loan weight = 1 / n_loans_of_borrower, then recomputes
AUC, mid-keep EO, and CoF at |EOD| <= 0.05 with accept >= 50% for boosting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.cost_of_fairness import select_at_fairness_target  # noqa: E402
from src.io_artifacts import load_scores  # noqa: E402

WINDOWS = ("train", "oot", "covid")
MODEL = "xgboost"
TARGET = 0.05
MIN_ACCEPT = 0.5
MARGIN = 0.08
LGD = 0.75


def borrower_weights(username: pd.Series) -> np.ndarray:
    counts = username.groupby(username).transform("size").to_numpy(dtype=float)
    return 1.0 / np.maximum(counts, 1.0)


def weighted_mean(x: np.ndarray, w: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        x = x[mask]
        w = w[mask]
    if len(x) == 0 or float(w.sum()) <= 0:
        return float("nan")
    return float(np.average(x, weights=w))


def equal_opportunity_weighted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    w: np.ndarray,
) -> float:
    good = y_true == 0
    rates = []
    for g in (0, 1):
        m = good & (sensitive == g)
        rates.append(weighted_mean(y_pred.astype(float), w, m))
    return rates[1] - rates[0]


def utility(y_score: np.ndarray, amount: np.ndarray) -> np.ndarray:
    p = y_score
    a = amount
    return (1.0 - p) * (MARGIN * a) - p * (LGD * a)


def frontier_weighted(df: pd.DataFrame) -> pd.DataFrame:
    y_true = df["y_true"].to_numpy()
    y_score = df["y_score"].to_numpy()
    sensitive = df["sensitive"].to_numpy()
    amount = df["amount"].to_numpy(dtype=float)
    w = borrower_weights(df["username"])
    try:
        auc = float(roc_auc_score(y_true, y_score, sample_weight=w))
    except ValueError:
        auc = float("nan")

    rows = []
    for t in config.COST_OF_FAIRNESS_THRESHOLD_GRID:
        accept = y_score < t
        y_pred = accept.astype(int)
        eod = equal_opportunity_weighted(y_true, y_pred, sensitive, w)
        u = utility(y_score, amount)
        rows.append(
            {
                "threshold": float(t),
                "accept_rate": weighted_mean(accept.astype(float), w),
                "n_accepted": int(accept.sum()),
                "auc": auc,
                "fairness": float(eod),
                "fairness_abs": float(abs(eod)),
                "profit_mean": weighted_mean(u, w, accept),
            }
        )
    return pd.DataFrame(rows)


def mid_keep_row(frontier: pd.DataFrame, target: float = 0.5) -> pd.Series:
    return frontier.iloc[(frontier["accept_rate"] - target).abs().argmin()]


def summarise_window(window: str) -> dict:
    scores = load_scores(MODEL, window)
    if "username" not in scores.columns:
        raise KeyError(f"username missing on {MODEL}__{window}")

    # Unweighted baseline via same grid for a fair comparison
    from src.evaluation.cost_of_fairness import frontier_from_scores_frame

    fr_u = frontier_from_scores_frame(scores)
    mid_u = mid_keep_row(fr_u)
    cof_u = select_at_fairness_target(fr_u, TARGET, min_accept_rate=MIN_ACCEPT)

    fr_w = frontier_weighted(scores)
    mid_w = mid_keep_row(fr_w)
    cof_w = select_at_fairness_target(fr_w, TARGET, min_accept_rate=MIN_ACCEPT)

    n_borrowers = scores["username"].nunique()
    return {
        "model": MODEL,
        "window": window,
        "n_loans": len(scores),
        "n_borrowers": int(n_borrowers),
        "auc_unweighted": float(mid_u["auc"]),
        "auc_equal_weight": float(mid_w["auc"]),
        "mid_eod_abs_unweighted": float(mid_u["fairness_abs"]),
        "mid_eod_abs_equal_weight": float(mid_w["fairness_abs"]),
        "mid_profit_unweighted": float(mid_u["profit_mean"]),
        "mid_profit_equal_weight": float(mid_w["profit_mean"]),
        "cof05_unweighted": float(cof_u["cost_of_fairness_mean"]),
        "cof05_equal_weight": float(cof_w["cost_of_fairness_mean"]),
        "cof05_feasible_unweighted": bool(cof_u["feasible"]),
        "cof05_feasible_equal_weight": bool(cof_w["feasible"]),
    }


def write_latex(table: pd.DataFrame, path: Path) -> None:
    order = {"train": 0, "oot": 1, "covid": 2}
    table = table.sort_values("window", key=lambda s: s.map(order))
    labels = {"train": "Training", "oot": "Out of time", "covid": "COVID"}
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Equal weight per borrower vs loan-level weights, gradient boosting. "
        r"Each borrower receives total weight one (loan weight $1/n_i$). "
        r"Mid-keep is the cutoff nearest a 50\% keep rate. "
        r"EOD is the signed equal-opportunity difference, and CoF is the cost of holding $|$EOD$|\le 0.05$ with keep at least 50\%.}",
        r"\label{tab:t12_borrower_weight}",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Window & AUC (loan) & AUC (eq.\ wt) & $|$EOD$|$ mid (loan) & $|$EOD$|$ mid (eq.\ wt) "
        r"& CoF 0.05 (loan) & CoF 0.05 (eq.\ wt) \\",
        r"\midrule",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"{labels[r['window']]} & "
            f"{r['auc_unweighted']:.3f} & {r['auc_equal_weight']:.3f} & "
            f"{r['mid_eod_abs_unweighted']:.3f} & {r['mid_eod_abs_equal_weight']:.3f} & "
            f"{r['cof05_unweighted']:.1f} & {r['cof05_equal_weight']:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    rows = [summarise_window(w) for w in WINDOWS]
    table = pd.DataFrame(rows)
    out_csv = config.ANALYSIS_DIR / "borrower_equal_weight_xgboost.csv"
    table.to_csv(out_csv, index=False)
    print(table.to_string(index=False))
    print(f"Wrote {out_csv}")

    # Inside the thesis workspace, also refresh the LaTeX table used by the manuscript.
    thesis_tables = ROOT.parent / "thesis" / "tables"
    if thesis_tables.is_dir():
        tex_path = thesis_tables / "t12_borrower_weight.tex"
        write_latex(table, tex_path)
        print(f"Wrote {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
