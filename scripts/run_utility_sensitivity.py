#!/usr/bin/env python3
"""Margin/LGD sensitivity on saved scores (no retrain needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.frontier import evaluate_frontier  # noqa: E402
from src.evaluation.report import write_json  # noqa: E402
from src.io_artifacts import list_score_keys, load_scores  # noqa: E402


def main() -> int:
    keys = list_score_keys()
    if not keys:
        print("No saved scores. Run scripts/run_baseline_frontier.py first.")
        return 1

    rows = []
    # Focus on main story: xgboost + logistic × all windows
    for model, window in keys:
        scores = load_scores(model, window)
        for margin in config.SENSITIVITY_MARGIN_RATES:
            for lgd in config.SENSITIVITY_LGDS:
                frontier = evaluate_frontier(
                    y_true=scores["y_true"].to_numpy(),
                    y_score=scores["y_score"].to_numpy(),
                    sensitive=scores["sensitive"].to_numpy(),
                    amount=scores["amount"].to_numpy(),
                    profit_metric_name="expected_cost_utility",
                    profit_kwargs={"margin_rate": margin, "lgd": lgd},
                    thresholds=config.COST_OF_FAIRNESS_THRESHOLD_GRID,
                )
                # summarise at accept~0.5 and at best mean utility
                mid = frontier.iloc[(frontier["accept_rate"] - 0.5).abs().argmin()]
                best = frontier.loc[frontier["profit_mean"].idxmax()]
                break_even = margin / (margin + lgd)
                rows.append(
                    {
                        "model": model,
                        "window": window,
                        "margin_rate": margin,
                        "lgd": lgd,
                        "break_even_pd": break_even,
                        "auc": float(mid["auc"]),
                        "mid_accept_rate": float(mid["accept_rate"]),
                        "mid_fairness_abs": float(mid["fairness_abs"]),
                        "mid_profit_mean": float(mid["profit_mean"]),
                        "best_profit_mean": float(best["profit_mean"]),
                        "best_threshold": float(best["threshold"]),
                        "best_fairness_abs": float(best["fairness_abs"]),
                    }
                )
        print(f"done {model} / {window}")

    out = pd.DataFrame(rows)
    out_path = config.ANALYSIS_DIR / "utility_sensitivity.csv"
    out.to_csv(out_path, index=False)
    write_json(
        config.ANALYSIS_DIR / "utility_sensitivity_meta.json",
        {
            "margin_rates": list(config.SENSITIVITY_MARGIN_RATES),
            "lgds": list(config.SENSITIVITY_LGDS),
            "n_rows": len(out),
            "artefact": "outputs/analysis/utility_sensitivity.csv",
        },
    )
    print(f"Wrote {out_path}")

    # Plot: for default LGD, mean utility at mid-accept vs margin, by window (xgboost)
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sub = out[(out["model"] == "xgboost") & (out["lgd"] == config.UTILITY_LGD)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for window, g in sub.groupby("window"):
        g = g.sort_values("margin_rate")
        ax.plot(g["margin_rate"], g["mid_profit_mean"], marker="o", label=window)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Margin rate")
    ax.set_ylabel("Mean utility @ accept≈0.5")
    ax.set_title(f"XGBoost utility sensitivity (LGD={config.UTILITY_LGD})")
    ax.legend(title="window")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "sensitivity_margin_xgboost.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {fig_dir / 'sensitivity_margin_xgboost.png'}")

    # Qualitative H1 check: does window ranking of mid_profit_mean stay stable across params?
    # Compare train vs covid gap at each param for xgboost
    gaps = []
    xgb = out[out["model"] == "xgboost"]
    for (margin, lgd), g in xgb.groupby(["margin_rate", "lgd"]):
        tr = g.loc[g["window"] == "train", "mid_profit_mean"]
        cv = g.loc[g["window"] == "covid", "mid_profit_mean"]
        if len(tr) and len(cv):
            gaps.append(
                {
                    "margin_rate": margin,
                    "lgd": lgd,
                    "covid_minus_train_mid_util": float(cv.iloc[0] - tr.iloc[0]),
                }
            )
    gap_df = pd.DataFrame(gaps)
    gap_path = config.ANALYSIS_DIR / "utility_sensitivity_covid_minus_train.csv"
    gap_df.to_csv(gap_path, index=False)
    print(f"Wrote {gap_path}")
    print(
        "COVID−train mid utility: "
        f"min={gap_df['covid_minus_train_mid_util'].min():.1f}  "
        f"max={gap_df['covid_minus_train_mid_util'].max():.1f}  "
        f"same_sign={((gap_df['covid_minus_train_mid_util'] > 0).all() or (gap_df['covid_minus_train_mid_util'] < 0).all())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
