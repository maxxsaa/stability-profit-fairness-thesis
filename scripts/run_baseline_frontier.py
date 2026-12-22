#!/usr/bin/env python3
"""Fit baseline models and save models, scores, frontiers, and run metadata."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.attributes import get_attribute  # noqa: E402
from src.data import build_analysis_frame  # noqa: E402
from src.evaluation import frontier_for_frame  # noqa: E402
from src.evaluation.report import (  # noqa: E402
    default_run_manifest,
    frontier_window_summary,
    write_json,
)
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.io_artifacts import borrower_columns, save_model, save_scores  # noqa: E402
from src.models import get_model  # noqa: E402
from src.windows import list_windows  # noqa: E402


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_analysis_frame()
    feature_cols = model_feature_columns()
    attr = get_attribute()
    print(f"Features ({len(feature_cols)}): {feature_cols}")

    train = df[df["is_train"]].copy()
    X_train = coerce_feature_frame(train, feature_cols)
    y_train = train["default_12m"].to_numpy()
    print(f"Train n={len(train):,}  default_rate={y_train.mean():.3f}")

    models = ["logistic", "xgboost"]
    all_frontiers: list[pd.DataFrame] = []
    window_sizes = {w: int(df[f"is_{w}"].sum()) for w in list_windows()}

    for model_name in models:
        print(f"\n=== {model_name} ===")
        model = get_model(model_name)
        model.fit(X_train, y_train)
        save_model(model, model_name, tag="train_only")
        print(f"  saved model tag=train_only")

        for window in list_windows():
            part = df[df[f"is_{window}"]].copy()
            if part.empty:
                print(f"  {window}: empty, skip")
                continue
            X = coerce_feature_frame(part, feature_cols)
            scores = model.predict_proba(X)
            save_scores(
                model=model_name,
                window=window,
                y_true=part["default_12m"].to_numpy(),
                y_score=scores,
                sensitive=attr.encoded(part),
                amount=pd.to_numeric(part["Amount"], errors="coerce").fillna(0).to_numpy(),
                extra=borrower_columns(part, id_prefix=window),
            )
            frontier = frontier_for_frame(part, scores)
            frontier.insert(0, "window", window)
            frontier.insert(0, "model", model_name)
            frontier.insert(2, "n_window", len(part))
            all_frontiers.append(frontier)

            mid = frontier.iloc[(frontier["accept_rate"] - 0.5).abs().argmin()]
            print(
                f"  {window:6s} n={len(part):5,}  auc={mid['auc']:.3f}  "
                f"near accept~0.5: |EOD|={mid['fairness_abs']:.3f}  "
                f"mean_util={mid['profit_mean']:.2f}"
            )

    out = pd.concat(all_frontiers, ignore_index=True)
    out_path = config.ANALYSIS_DIR / "frontiers_baseline.csv"
    out.to_csv(out_path, index=False)

    summary_rows = frontier_window_summary(out)
    for row in summary_rows:
        row["n_window"] = window_sizes.get(row["window"])

    manifest = default_run_manifest(
        features=feature_cols,
        artefacts={
            "frontiers_csv": "outputs/analysis/frontiers_baseline.csv",
            "window_summary_json": "outputs/analysis/frontier_window_summary.json",
            "scores_dir": "outputs/analysis/scores/",
            "models_dir": "outputs/analysis/models/",
        },
        window_sizes=window_sizes,
    )
    write_json(config.ANALYSIS_DIR / "run_manifest.json", manifest)
    write_json(config.ANALYSIS_DIR / "frontier_window_summary.json", summary_rows)
    print(f"\nWrote {out_path}")
    print(f"Break-even PD ≈ {manifest['break_even_pd']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
