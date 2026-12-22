#!/usr/bin/env python3
"""Adaptation / retrain experiment (H2): compare train policies on COVID eval."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.attributes import get_attribute  # noqa: E402
from src.data import build_analysis_frame  # noqa: E402
from src.evaluation.frontier import evaluate_frontier  # noqa: E402
from src.evaluation.report import write_json  # noqa: E402
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.io_artifacts import borrower_columns, save_model, save_scores  # noqa: E402
from src.models import get_model  # noqa: E402


def mask_span(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    dates = pd.to_datetime(df["LoanDate"], errors="coerce")
    return (dates >= start) & (dates < end)


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_analysis_frame()
    feature_cols = model_feature_columns()
    attr = get_attribute()
    eval_name = config.ADAPTATION_EVAL_WINDOW
    eval_df = df[df[f"is_{eval_name}"]].copy()
    if eval_df.empty:
        print(f"Eval window '{eval_name}' is empty.")
        return 1

    X_eval = coerce_feature_frame(eval_df, feature_cols)
    y_eval = eval_df["default_12m"].to_numpy()
    sens = attr.encoded(eval_df)
    amount = pd.to_numeric(eval_df["Amount"], errors="coerce").fillna(0).to_numpy()

    models = ["logistic", "xgboost"]
    all_frontiers = []
    summary = []

    for model_name in models:
        print(f"\n=== {model_name} ===")
        for policy, (start, end) in config.ADAPTATION_TRAIN_WINDOWS.items():
            train_df = df[mask_span(df, start, end)].copy()
            X_train = coerce_feature_frame(train_df, feature_cols)
            y_train = train_df["default_12m"].to_numpy()
            model = get_model(model_name)
            model.fit(X_train, y_train)
            save_model(model, model_name, tag=policy)

            scores = model.predict_proba(X_eval)
            save_scores(
                model=f"{model_name}__adapt_{policy}",
                window=eval_name,
                y_true=y_eval,
                y_score=scores,
                sensitive=sens,
                amount=amount,
                extra=borrower_columns(eval_df, id_prefix=f"{eval_name}_{policy}"),
            )
            frontier = evaluate_frontier(
                y_true=y_eval,
                y_score=scores,
                sensitive=sens,
                amount=amount,
                thresholds=config.COST_OF_FAIRNESS_THRESHOLD_GRID,
            )
            frontier.insert(0, "eval_window", eval_name)
            frontier.insert(0, "train_policy", policy)
            frontier.insert(0, "model", model_name)
            frontier.insert(3, "n_train", len(train_df))
            frontier.insert(4, "n_eval", len(eval_df))
            all_frontiers.append(frontier)

            mid = frontier.iloc[(frontier["accept_rate"] - 0.5).abs().argmin()]
            best = frontier.loc[frontier["profit_mean"].idxmax()]
            summary.append(
                {
                    "model": model_name,
                    "train_policy": policy,
                    "n_train": len(train_df),
                    "n_eval": len(eval_df),
                    "auc": float(mid["auc"]),
                    "mid_accept_rate": float(mid["accept_rate"]),
                    "mid_fairness_abs": float(mid["fairness_abs"]),
                    "mid_profit_mean": float(mid["profit_mean"]),
                    "best_profit_mean": float(best["profit_mean"]),
                    "best_threshold": float(best["threshold"]),
                }
            )
            print(
                f"  {policy:16s} n_train={len(train_df):6,}  "
                f"auc={mid['auc']:.3f}  mid_|EOD|={mid['fairness_abs']:.3f}  "
                f"mid_mean_u={mid['profit_mean']:.1f}"
            )

    frontiers = pd.concat(all_frontiers, ignore_index=True)
    f_path = config.ANALYSIS_DIR / "frontiers_adaptation.csv"
    frontiers.to_csv(f_path, index=False)
    s_path = config.ANALYSIS_DIR / "adaptation_summary.json"
    write_json(s_path, summary)
    write_json(
        config.ANALYSIS_DIR / "adaptation_meta.json",
        {
            "eval_window": eval_name,
            "train_policies": config.ADAPTATION_TRAIN_WINDOWS,
            "artefacts": {
                "frontiers": "outputs/analysis/frontiers_adaptation.csv",
                "summary": "outputs/analysis/adaptation_summary.json",
            },
        },
    )
    print(f"\nWrote {f_path}")
    print(f"Wrote {s_path}")

    # Plot AUC and mid utility by policy for xgboost
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sdf = pd.DataFrame(summary)
    for model_name in models:
        sub = sdf[sdf["model"] == model_name]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        axes[0].bar(sub["train_policy"], sub["auc"], color=["#4C78A8", "#F58518", "#54A24B"])
        axes[0].set_ylim(0.5, 1.0)
        axes[0].set_title(f"{model_name}: AUC on COVID")
        axes[0].tick_params(axis="x", rotation=20)
        axes[0].grid(True, axis="y", alpha=0.3)
        axes[1].bar(sub["train_policy"], sub["mid_profit_mean"], color=["#4C78A8", "#F58518", "#54A24B"])
        axes[1].axhline(0, color="black", linewidth=0.8, alpha=0.5)
        axes[1].set_title(f"{model_name}: mean util @ accept≈0.5")
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        out = fig_dir / f"adaptation_{model_name}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Wrote {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
