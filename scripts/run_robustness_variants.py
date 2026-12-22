#!/usr/bin/env python3
"""Robustness variants: Gender-as-feature, DP cost-of-fairness, volume floor 30%.

Exploratory — compares how headline numbers move under alternate design choices.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.attributes import get_attribute  # noqa: E402
from src.data import build_analysis_frame  # noqa: E402
from src.evaluation.cost_of_fairness import (  # noqa: E402
    frontier_from_scores_frame,
    select_at_fairness_target,
)
from src.evaluation.frontier import frontier_for_frame  # noqa: E402
from src.evaluation.report import write_json  # noqa: E402
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.io_artifacts import load_scores, save_model, save_scores  # noqa: E402
from src.models import get_model  # noqa: E402
from src.windows import list_windows  # noqa: E402


def _fit_gender_as_feature(df: pd.DataFrame) -> list[dict]:
    """Retrain xgboost with Gender included; save scores under xgboost_genderfeat."""
    feature_cols = model_feature_columns(include_protected=True)
    attr = get_attribute()
    train = df[df["is_train"]].copy()
    X_train = coerce_feature_frame(train, feature_cols)
    y_train = train["default_12m"].to_numpy()
    print(f"Gender-as-feature columns ({len(feature_cols)}): {feature_cols}")

    model = get_model("xgboost")
    model.fit(X_train, y_train)
    save_model(model, "xgboost", tag="train_only_genderfeat")

    rows = []
    for window in list_windows():
        part = df[df[f"is_{window}"]].copy()
        if part.empty:
            continue
        X = coerce_feature_frame(part, feature_cols)
        scores = model.predict_proba(X)
        save_scores(
            model="xgboost_genderfeat",
            window=window,
            y_true=part["default_12m"].to_numpy(),
            y_score=scores,
            sensitive=attr.encoded(part),
            amount=pd.to_numeric(part["Amount"], errors="coerce").fillna(0).to_numpy(),
        )
        frontier = frontier_for_frame(part, scores)
        mid = frontier.iloc[(frontier["accept_rate"] - 0.5).abs().argmin()]
        rows.append(
            {
                "variant": "gender_as_feature",
                "model": "xgboost_genderfeat",
                "window": window,
                "auc": float(mid["auc"]),
                "mid_eod_abs": float(mid["fairness_abs"]),
                "mid_profit_mean": float(mid["profit_mean"]),
            }
        )
        print(
            f"  genderfeat {window}: auc={mid['auc']:.3f}  "
            f"|EOD|@~0.5={mid['fairness_abs']:.3f}"
        )
    return rows


def _cost_table_for_scores(
    model_tag: str,
    window: str,
    *,
    fairness_col: str,
    variant: str,
    floors=(0.30, 0.50),
    targets=(0.02, 0.05),
) -> list[dict]:
    scores = load_scores(model_tag, window)
    frontier = frontier_from_scores_frame(scores)
    # Ensure DP columns exist (frontier_from_scores_frame uses primary+secondary)
    if fairness_col not in frontier.columns:
        return []
    out = []
    for floor in floors:
        for target in targets:
            sel = select_at_fairness_target(
                frontier,
                target,
                fairness_col=fairness_col,
                min_accept_rate=floor,
            )
            out.append(
                {
                    "variant": variant,
                    "model": model_tag,
                    "window": window,
                    "fairness_col": fairness_col,
                    "target_abs": target,
                    "min_accept_rate": floor,
                    "feasible": sel["feasible"],
                    "cost_of_fairness_mean": sel["cost_of_fairness_mean"],
                    "profit_mean": sel["profit_mean"],
                    "best_profit_mean": sel["best_profit_mean"],
                    "fairness_abs": sel["fairness_abs"],
                    "accept_rate": sel["accept_rate"],
                    "auc": sel["auc"],
                }
            )
    return out


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_analysis_frame()

    print("=== Variant A: Gender as feature (xgboost) ===")
    mid_rows = _fit_gender_as_feature(df)

    # Baseline mid-points for comparison
    for window in list_windows():
        try:
            scores = load_scores("xgboost", window)
        except FileNotFoundError:
            continue
        frontier = frontier_from_scores_frame(scores)
        mid = frontier.iloc[(frontier["accept_rate"] - 0.5).abs().argmin()]
        mid_rows.append(
            {
                "variant": "baseline_no_gender_feature",
                "model": "xgboost",
                "window": window,
                "auc": float(mid["auc"]),
                "mid_eod_abs": float(mid["fairness_abs"]),
                "mid_profit_mean": float(mid["profit_mean"]),
            }
        )

    mid_df = pd.DataFrame(mid_rows)
    mid_path = config.ANALYSIS_DIR / "robustness_midpoints.csv"
    mid_df.to_csv(mid_path, index=False)

    print("\n=== Variant B/C: EO vs DP cost-of-fairness; floors 30% & 50% ===")
    cost_rows: list[dict] = []
    for model_tag in ("xgboost", "xgboost_genderfeat", "logistic"):
        for window in list_windows():
            for fairness_col, variant in (
                ("fairness_abs", "eo_primary"),
                ("fairness_abs__equal_opportunity", "eo_named"),
                ("fairness_abs__demographic_parity", "dp_secondary"),
            ):
                try:
                    cost_rows.extend(
                        _cost_table_for_scores(
                            model_tag,
                            window,
                            fairness_col=fairness_col,
                            variant=variant,
                        )
                    )
                except FileNotFoundError:
                    continue
                except KeyError:
                    continue

    cost_df = pd.DataFrame(cost_rows).drop_duplicates(
        subset=["model", "window", "fairness_col", "target_abs", "min_accept_rate"]
    )
    cost_path = config.ANALYSIS_DIR / "robustness_cost_of_fairness.csv"
    cost_df.to_csv(cost_path, index=False)

    # Compact comparison: xgb EO vs DP at |gap|<=0.02, floors 30/50
    print("\nXGB cost @ |gap|<=0.02 (baseline scores):")
    show = cost_df[
        (cost_df["model"] == "xgboost")
        & (cost_df["target_abs"] == 0.02)
        & (cost_df["fairness_col"].isin(["fairness_abs", "fairness_abs__demographic_parity"]))
    ]
    for _, r in show.sort_values(["fairness_col", "min_accept_rate", "window"]).iterrows():
        print(
            f"  {r['fairness_col']:36s} floor={r['min_accept_rate']}  "
            f"{r['window']:6s}  cost={r['cost_of_fairness_mean']:.2f}  "
            f"util={r['profit_mean']:.2f}  feas={r['feasible']}"
        )

    print("\nGender-feature vs baseline cost @ EO |gap|<=0.02, accept>=0.5:")
    for window in list_windows():
        for model_tag in ("xgboost", "xgboost_genderfeat"):
            hit = cost_df[
                (cost_df["model"] == model_tag)
                & (cost_df["window"] == window)
                & (cost_df["fairness_col"] == "fairness_abs")
                & (cost_df["target_abs"] == 0.02)
                & (cost_df["min_accept_rate"] == 0.50)
            ]
            if hit.empty:
                continue
            r = hit.iloc[0]
            print(
                f"  {model_tag:22s} {window:6s}  cost={r['cost_of_fairness_mean']:.2f}  "
                f"util={r['profit_mean']:.2f}"
            )

    write_json(
        config.ANALYSIS_DIR / "robustness_meta.json",
        {
            "variants": [
                "Gender as feature (xgboost_genderfeat)",
                "Demographic parity cost-of-fairness",
                "Volume floors 30% and 50%",
            ],
            "note": "Exploratory sensitivity; primary thesis metric remains EO without Gender as feature.",
        },
    )
    print(f"\nWrote {mid_path}")
    print(f"Wrote {cost_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
