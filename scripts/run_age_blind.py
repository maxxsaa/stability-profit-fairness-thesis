#!/usr/bin/env python3
"""Age-blind refit: does the age gap come from the Age input or from its correlates?

Age is a model input in the main design, so the age gap there partly measures
how the model uses age. This script refits both models on the same training
book without Age and compares, loan by loan, the under-25 gap with and without
the Age input. Each model gets its own half-keep cutoff per window.

Writes:
  - age_blind_summary.csv     point + 95% cluster-bootstrap interval, per model
  - age_blind_contrasts.csv   paired COVID − training / out-of-time differences
  - age_blind_bands.csv       keep rate among repayers by age band, both models
Saves scores as {model}_noage__{window}.parquet and models with tag train_only_noage.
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
from src.attributes import get_attribute  # noqa: E402
from src.evaluation.cluster_stats import cluster_bootstrap, contrasts, summarize  # noqa: E402
from src.evaluation.group_gaps import (  # noqa: E402
    cost_of_fairness,
    keep_gap,
    keep_matrix,
    loan_utility,
    mid_index,
)
from src.evaluation.score_frames import load_window  # noqa: E402
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.io_artifacts import borrower_columns, save_model, save_scores  # noqa: E402
from src.models import get_model  # noqa: E402

WINDOWS = ("train", "oot", "covid")
MODELS = ("xgboost", "logistic")
YOUNG_TARGETS = (0.05, 0.10)
PAIRS = (("covid", "train"), ("covid", "oot"), ("oot", "train"))


def refit_without_age(frame: pd.DataFrame, model_name: str) -> None:
    cols = [c for c in model_feature_columns() if c != config.AGE_COL]
    attr = get_attribute()
    train = frame[frame["is_train"]]
    model = get_model(model_name)
    model.fit(coerce_feature_frame(train, cols), train["default_12m"].to_numpy())
    save_model(model, model_name, tag="train_only_noage")
    for window in WINDOWS:
        part = frame[frame[f"is_{window}"]]
        save_scores(
            model=f"{model_name}_noage",
            window=window,
            y_true=part["default_12m"].to_numpy(),
            y_score=model.predict_proba(coerce_feature_frame(part, cols)),
            sensitive=attr.encoded(part),
            amount=part["Amount"].fillna(0).to_numpy(),
            extra=borrower_columns(part, id_prefix=window),
        )


def _one(y, p, a, young, ee, female, male, prefix: str) -> dict:
    keep = keep_matrix(p)
    k = keep[:, mid_index(keep)]
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    out = {
        f"{prefix}auc": auc,
        f"{prefix}eo_young": keep_gap(k, y, young, ~young),
        f"{prefix}dp_young": float(k[young].mean() - k[~young].mean()),
        f"{prefix}eo_young_within_ee": keep_gap(k, y, young & ee, ~young & ee),
        f"{prefix}eo_gender": keep_gap(k, y, female, male),
        f"{prefix}mean_p_young_minus_rest": float(p[young].mean() - p[~young].mean()),
    }
    u = loan_utility(p, a)
    for target in YOUNG_TARGETS:
        c = cost_of_fairness(keep, y, u, young, ~young, target=target, floor=0.50)
        tag = f"{target:.2f}".replace("0.", "")
        out[f"{prefix}cof_young_{tag}"] = c["cost"]
        out[f"{prefix}cof_young_{tag}_fair_keep"] = c["fair_keep"]
    return out


def stats(df: pd.DataFrame) -> dict:
    y = df["y"].to_numpy()
    a = df["amount"].to_numpy()
    young = df["young"].to_numpy()
    ee = df["ee"].to_numpy()
    female = df["female"].to_numpy()
    male = df["male"].to_numpy()
    w = _one(y, df["p"].to_numpy(), a, young, ee, female, male, "with_age_")
    b = _one(y, df["p_noage"].to_numpy(), a, young, ee, female, male, "no_age_")
    out = {**w, **b}
    out["diff_eo_young"] = b["no_age_eo_young"] - w["with_age_eo_young"]
    out["diff_auc"] = b["no_age_auc"] - w["with_age_auc"]
    out["diff_eo_gender"] = b["no_age_eo_gender"] - w["with_age_eo_gender"]
    return out


def band_table(model: str, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for window, df in frames.items():
        good = df["y"].to_numpy() == 0
        band = df["band"].to_numpy()
        for col, label in (("p", "with_age"), ("p_noage", "no_age")):
            keep = keep_matrix(df[col].to_numpy())
            k = keep[:, mid_index(keep)]
            for _, _, name in config.AGE_BANDS:
                m = good & (band == name)
                rows.append(
                    {
                        "model": model,
                        "window": window,
                        "scores": label,
                        "band": name,
                        "n_repayers": int(m.sum()),
                        "keep_rate_repayers": float(k[m].mean()) if m.any() else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"
    frame = pd.read_parquet(analysis / "analysis_frame.parquet")
    summaries, contrast_rows, bands = [], [], []
    for model in MODELS:
        print(f"=== refit {model} without Age ===", flush=True)
        refit_without_age(frame, model)
        frames = {}
        for window in WINDOWS:
            base = load_window(model, window)
            blind = load_window(f"{model}_noage", window)
            if not np.array_equal(base["y"].to_numpy(), blind["y"].to_numpy()):
                raise RuntimeError(f"{model}/{window}: rows do not align")
            base["p_noage"] = blind["p"].to_numpy()
            frames[window] = base
        points, arrays = cluster_bootstrap(
            frames,
            stats,
            n_boot=config.SECONDARY_BOOTSTRAP_N,
            seed=config.SECONDARY_BOOTSTRAP_SEED,
        )
        summaries.append(summarize(points, arrays, group=model))
        contrast_rows.append(contrasts(points, arrays, PAIRS, group=model))
        bands.append(band_table(model, frames))
    summary = pd.concat(summaries, ignore_index=True)
    contrast_df = pd.concat(contrast_rows, ignore_index=True)
    band_df = pd.concat(bands, ignore_index=True)
    summary.to_csv(analysis / "age_blind_summary.csv", index=False)
    contrast_df.to_csv(analysis / "age_blind_contrasts.csv", index=False)
    band_df.to_csv(analysis / "age_blind_bands.csv", index=False)
    summary.to_csv(thesis / "table18_age_blind.csv", index=False)
    contrast_df.to_csv(thesis / "table18b_age_blind_contrasts.csv", index=False)
    band_df.to_csv(thesis / "table18c_age_blind_bands.csv", index=False)
    key = ["with_age_auc", "no_age_auc", "with_age_eo_young", "no_age_eo_young", "diff_eo_young",
           "with_age_eo_young_within_ee", "no_age_eo_young_within_ee", "no_age_cof_young_05", "with_age_cof_young_05"]
    print(summary[summary["metric"].isin(key)].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
