#!/usr/bin/env python3
"""Out-of-fold scores for the training window.

The main models are fit on the whole training window and then score the same
loans, so training-window metrics are in-sample. This check refits each model
five times, holding out one fifth of the borrowers each time, and scores every
training loan with a model that did not see that borrower. Later windows are
unchanged: they are already out of sample.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.attributes import get_attribute  # noqa: E402
from src.data import build_analysis_frame  # noqa: E402
from src.evaluation.cluster_bootstrap import bootstrap_paired, summarize_contrasts  # noqa: E402
from src.evaluation.prespecified import point_metrics  # noqa: E402
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.io_artifacts import borrower_columns, load_scores, save_scores  # noqa: E402
from src.models import get_model  # noqa: E402

N_FOLDS = 5


def signed_mid_eod(y: np.ndarray, p: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    accept = p[:, None] < grid[None, :]
    mid = int(np.argmin(np.abs(accept.mean(axis=0) - 0.5)))
    good = y == 0
    female = accept[good & (s == config.GENDER_FEMALE), mid].mean()
    male = accept[good & (s == config.GENDER_MALE), mid].mean()
    return float(female - male), float(accept[:, mid].mean())


def summarise(label: str, model: str, y, p, s, a) -> dict:
    m = point_metrics(y, p, s, a)
    eod, keep = signed_mid_eod(y, p, s)
    return {
        "model": model,
        "scores": label,
        "auc": m["auc"],
        "mid_keep": keep,
        "mid_eod_signed": eod,
        "mid_eod_abs": m["mid_eod_abs"],
        "cof_0.05_acc50": m["cof_0.05_acc50_cost"],
        "cof_0.02_acc50": m["cof_0.02_acc50_cost"],
        "calibration_gap": float(np.mean(p) - np.mean(y)),
    }


def main() -> int:
    df = build_analysis_frame()
    feature_cols = model_feature_columns()
    attr = get_attribute()
    train = df[df["is_train"]].reset_index(drop=True)
    X = coerce_feature_frame(train, feature_cols)
    y = train["default_12m"].to_numpy()
    s = attr.encoded(train)
    a = pd.to_numeric(train["Amount"], errors="coerce").fillna(0).to_numpy()
    groups = borrower_columns(train, id_prefix="train")["username"]

    rows = []
    for model_name in ("xgboost", "logistic"):
        oof = np.full(len(train), np.nan)
        for fit_idx, hold_idx in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
            model = get_model(model_name)
            model.fit(X.iloc[fit_idx], y[fit_idx])
            oof[hold_idx] = model.predict_proba(X.iloc[hold_idx])
        save_scores(
            model=f"{model_name}__oof",
            window="train",
            y_true=y,
            y_score=oof,
            sensitive=s,
            amount=a,
            extra=borrower_columns(train, id_prefix="train"),
        )
        insample = load_scores(model_name, "train")
        rows.append(
            summarise(
                "in_sample",
                model_name,
                insample["y_true"].to_numpy(),
                insample["y_score"].to_numpy(),
                insample["sensitive"].to_numpy(),
                insample["amount"].to_numpy(),
            )
        )
        rows.append(summarise("out_of_fold", model_name, y, oof, s, a))
        for window in ("oot", "covid"):
            sc = load_scores(model_name, window)
            rows.append(
                summarise(
                    window,
                    model_name,
                    sc["y_true"].to_numpy(),
                    sc["y_score"].to_numpy(),
                    sc["sensitive"].to_numpy(),
                    sc["amount"].to_numpy(),
                )
            )

    out = pd.DataFrame(rows)
    path = config.ANALYSIS_DIR / "train_holdout_check.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWrote {path}")

    frames = {
        "train": load_scores("xgboost__oof", "train"),
        "oot": load_scores("xgboost", "oot"),
        "covid": load_scores("xgboost", "covid"),
    }
    points, arrays, used = bootstrap_paired(frames)
    contrasts = pd.DataFrame(
        summarize_contrasts(
            points,
            arrays,
            (("covid", "train"), ("oot", "train"), ("covid", "oot")),
            group="xgboost_oof_train",
        )
    )
    c_path = config.ANALYSIS_DIR / "train_holdout_contrasts.csv"
    contrasts.to_csv(c_path, index=False)
    print(f"\nReplicates used: {used}")
    print(contrasts.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Wrote {c_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
