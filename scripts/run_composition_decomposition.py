#!/usr/bin/env python3
"""Composition tables + lightweight calibration/score-shift diagnostics by window.

Helps separate portfolio mix changes from score-trade-off movement.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.attributes import get_attribute  # noqa: E402
from src.data import build_analysis_frame  # noqa: E402
from src.evaluation.report import write_json  # noqa: E402
from src.io_artifacts import load_scores  # noqa: E402
from src.windows import list_windows  # noqa: E402


def _composition_row(part: pd.DataFrame, window: str, attr) -> dict:
    sens = attr.encoded(part)
    amount = pd.to_numeric(part["Amount"], errors="coerce")
    age = pd.to_numeric(part.get("Age"), errors="coerce")
    country = part["Country"] if "Country" in part.columns else None
    y = part["default_12m"].to_numpy()
    known = (sens == config.GENDER_MALE) | (sens == config.GENDER_FEMALE)
    row = {
        "window": window,
        "n": int(len(part)),
        "n_gender_known": int(known.sum()),
        "default_rate": float(np.mean(y)),
        # Shares of women and men are among loans with a recorded gender.
        "share_female": float(np.mean(sens[known] == config.GENDER_FEMALE)),
        "share_male": float(np.mean(sens[known] == config.GENDER_MALE)),
        "share_gender_undefined": float(np.mean(~known)),
        "mean_amount": float(amount.mean()),
        "median_amount": float(amount.median()),
        "mean_age": float(age.mean()) if age is not None else float("nan"),
    }
    # default rate by gender
    for g, label in ((0, "male"), (1, "female")):
        mask = sens == g
        row[f"default_rate_{label}"] = float(y[mask].mean()) if mask.any() else float("nan")
        row[f"mean_amount_{label}"] = float(amount[mask].mean()) if mask.any() else float("nan")
    if country is not None:
        shares = country.value_counts(normalize=True)
        for c, share in shares.items():
            row[f"share_country_{c}"] = float(share)
    return row


def _calibration_row(model: str, window: str) -> dict:
    scores = load_scores(model, window)
    y = scores["y_true"].to_numpy()
    p = scores["y_score"].to_numpy()
    sens = scores["sensitive"].to_numpy()
    amount = scores["amount"].to_numpy()
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    try:
        brier = float(brier_score_loss(y, p))
    except ValueError:
        brier = float("nan")

    # Decile calibration: mean predicted vs mean observed
    q = pd.qcut(p, q=10, duplicates="drop")
    cal = (
        pd.DataFrame({"y": y, "p": p, "bin": q})
        .groupby("bin", observed=True)
        .agg(mean_p=("p", "mean"), mean_y=("y", "mean"), n=("y", "size"))
    )
    cal_err = float(np.average(np.abs(cal["mean_p"] - cal["mean_y"]), weights=cal["n"]))

    row = {
        "model": model,
        "window": window,
        "auc": auc,
        "brier": brier,
        "mean_score": float(p.mean()),
        "mean_y": float(y.mean()),
        "calibration_gap_mean": float(p.mean() - y.mean()),
        "calibration_mae_decile": cal_err,
        "score_p10": float(np.quantile(p, 0.10)),
        "score_p50": float(np.quantile(p, 0.50)),
        "score_p90": float(np.quantile(p, 0.90)),
        "mean_amount": float(np.mean(amount)),
    }
    for g, label in ((0, "male"), (1, "female")):
        mask = sens == g
        if not mask.any():
            continue
        row[f"mean_score_{label}"] = float(p[mask].mean())
        row[f"mean_y_{label}"] = float(y[mask].mean())
        row[f"calibration_gap_{label}"] = float(p[mask].mean() - y[mask].mean())
        try:
            row[f"auc_{label}"] = float(roc_auc_score(y[mask], p[mask]))
        except ValueError:
            row[f"auc_{label}"] = float("nan")
    return row


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_analysis_frame()
    attr = get_attribute()

    comp_rows = []
    for window in list_windows():
        part = df[df[f"is_{window}"]].copy()
        if part.empty:
            continue
        comp_rows.append(_composition_row(part, window, attr))
    composition = pd.DataFrame(comp_rows)
    composition_path = config.ANALYSIS_DIR / "composition_by_window.csv"
    composition.to_csv(composition_path, index=False)

    # Deltas vs train
    deltas = []
    base = composition[composition["window"] == "train"].iloc[0]
    for _, row in composition.iterrows():
        if row["window"] == "train":
            continue
        d = {"window": row["window"], "vs": "train"}
        for col in (
            "default_rate",
            "share_female",
            "mean_amount",
            "mean_age",
            "default_rate_male",
            "default_rate_female",
        ):
            if col in composition.columns:
                d[f"delta_{col}"] = float(row[col] - base[col])
        deltas.append(d)
    delta_df = pd.DataFrame(deltas)
    delta_path = config.ANALYSIS_DIR / "composition_deltas_vs_train.csv"
    delta_df.to_csv(delta_path, index=False)

    cal_rows = []
    for model in ("xgboost", "logistic"):
        for window in list_windows():
            try:
                cal_rows.append(_calibration_row(model, window))
            except FileNotFoundError:
                continue
    calibration = pd.DataFrame(cal_rows)
    cal_path = config.ANALYSIS_DIR / "calibration_by_window.csv"
    calibration.to_csv(cal_path, index=False)

    # Narrative helper: relative contribution proxies (descriptive, not causal)
    narrative = []
    xgb = calibration[calibration["model"] == "xgboost"].set_index("window")
    if {"train", "oot", "covid"}.issubset(set(xgb.index)):
        for w in ("oot", "covid"):
            narrative.append(
                {
                    "window": w,
                    "delta_default_rate": float(
                        composition.set_index("window").loc[w, "default_rate"]
                        - composition.set_index("window").loc["train", "default_rate"]
                    ),
                    "delta_share_female": float(
                        composition.set_index("window").loc[w, "share_female"]
                        - composition.set_index("window").loc["train", "share_female"]
                    ),
                    "delta_mean_amount": float(
                        composition.set_index("window").loc[w, "mean_amount"]
                        - composition.set_index("window").loc["train", "mean_amount"]
                    ),
                    "delta_auc": float(xgb.loc[w, "auc"] - xgb.loc["train", "auc"]),
                    "delta_calibration_gap": float(
                        xgb.loc[w, "calibration_gap_mean"] - xgb.loc["train", "calibration_gap_mean"]
                    ),
                    "delta_brier": float(xgb.loc[w, "brier"] - xgb.loc["train", "brier"]),
                    "delta_score_p50": float(
                        xgb.loc[w, "score_p50"] - xgb.loc["train", "score_p50"]
                    ),
                }
            )
    narrative_df = pd.DataFrame(narrative)
    narr_path = config.ANALYSIS_DIR / "decomposition_deltas_xgb.csv"
    narrative_df.to_csv(narr_path, index=False)

    write_json(
        config.ANALYSIS_DIR / "composition_meta.json",
        {
            "note": (
                "Composition and calibration deltas are descriptive. "
                "They do not identify a causal COVID effect; they bound how much "
                "mix / base-rate / calibration shift accompanies frontier movement."
            ),
        },
    )

    print("Composition by window:")
    print(
        composition[
            [
                c
                for c in (
                    "window",
                    "n",
                    "default_rate",
                    "share_female",
                    "mean_amount",
                    "default_rate_male",
                    "default_rate_female",
                )
                if c in composition.columns
            ]
        ].to_string(index=False)
    )
    print("\nXGB calibration / score shift:")
    print(
        calibration[calibration["model"] == "xgboost"][
            [
                "window",
                "auc",
                "mean_score",
                "mean_y",
                "calibration_gap_mean",
                "brier",
                "score_p50",
            ]
        ].to_string(index=False)
    )
    print(f"\nWrote {composition_path}")
    print(f"Wrote {cal_path}")
    print(f"Wrote {narr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
