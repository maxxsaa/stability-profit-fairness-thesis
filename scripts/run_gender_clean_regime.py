#!/usr/bin/env python3
"""Gender audit restricted to the clean recording regime, with the sparse periods beside it.

The public Gender field records women mainly among new customers between the
8 August 2017 and 4 July 2019 breaks. From GENDER_CLEAN_START onward coverage is
comparable across customer types. The primary gender comparison is therefore

    out-of-time, clean part (4 Jul 2019 – Feb 2020)   vs   COVID (Mar – Jul 2020)

using the frozen training-window models. Each period gets its own half-keep
cutoff and its own cost-of-fairness search, as a lender would re-set the cutoff
per period. Training and the sparse part of out-of-time are reported for
reference only. Writes:
  - gender_clean_regime_summary.csv     point + 95% cluster-bootstrap interval
  - gender_clean_regime_contrasts.csv   paired differences between periods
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
from src.evaluation.cluster_stats import cluster_bootstrap, contrasts, summarize  # noqa: E402
from src.evaluation.group_gaps import (  # noqa: E402
    cost_of_fairness,
    keep_gap,
    keep_matrix,
    loan_utility,
    mid_index,
    standardised_gap,
)
from src.evaluation.score_frames import load_window  # noqa: E402

MODELS = ("xgboost", "logistic")
TARGETS = (0.02, 0.05)
PAIRS = (
    ("covid", "oot_clean"),
    ("oot_clean", "oot_sparse"),
    ("covid", "train"),
)


def periods(model: str) -> dict[str, pd.DataFrame]:
    oot = load_window(model, "oot")
    return {
        "train": load_window(model, "train"),
        "oot_sparse": oot[~oot["clean"]].reset_index(drop=True),
        "oot_clean": oot[oot["clean"]].reset_index(drop=True),
        "covid": load_window(model, "covid"),
    }


def stats(df: pd.DataFrame) -> dict:
    y = df["y"].to_numpy()
    p = df["p"].to_numpy()
    keep = keep_matrix(p)
    k = keep[:, mid_index(keep)]
    female = df["female"].to_numpy()
    male = df["male"].to_numpy()
    known = female | male
    ee = df["ee"].to_numpy()
    new = df["new_customer"].to_numpy()
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    out = {
        "n": float(len(df)),
        "share_female_recorded": float(female[known].mean()) if known.any() else float("nan"),
        "share_female_new": float(female[known & new].mean()) if (known & new).any() else float("nan"),
        "share_female_returning": float(female[known & ~new].mean()) if (known & ~new).any() else float("nan"),
        "auc": auc,
        "keep_rate": float(k.mean()),
        "eo_signed": keep_gap(k, y, female, male),
        "dp_signed": float(k[female].mean() - k[male].mean()) if female.any() and male.any() else float("nan"),
        "eo_within_ee": keep_gap(k, y, female & ee, male & ee),
        "eo_new": keep_gap(k, y, female & new, male & new),
        "eo_returning": keep_gap(k, y, female & ~new, male & ~new),
        "eo_std_cc": standardised_gap(k, y, female, male, df["country_customer"].to_numpy()),
    }
    out["eo_abs"] = abs(out["eo_signed"])
    u = loan_utility(p, df["amount"].to_numpy())
    for target in TARGETS:
        c = cost_of_fairness(keep, y, u, female, male, target=target, floor=0.50)
        tag = f"{target:.2f}".replace("0.", "")
        out[f"cof_{tag}"] = c["cost"]
        out[f"cof_{tag}_feasible"] = float(c["feasible"])
        out[f"cof_{tag}_fair_keep"] = c["fair_keep"]
        out["best_keep"] = c["best_keep"]
        out["best_value"] = c["best_value"]
    return out


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"
    summaries, contrast_rows = [], []
    for model in MODELS:
        frames = periods(model)
        for name, f in frames.items():
            print(f"{model}/{name}: n={len(f):,}  recorded female={f.loc[f['known'], 'female'].mean():.3f}")
        points, arrays = cluster_bootstrap(
            frames,
            stats,
            n_boot=config.SECONDARY_BOOTSTRAP_N,
            seed=config.SECONDARY_BOOTSTRAP_SEED,
        )
        summaries.append(summarize(points, arrays, group=model))
        contrast_rows.append(contrasts(points, arrays, PAIRS, group=model))
    summary = pd.concat(summaries, ignore_index=True)
    contrast_df = pd.concat(contrast_rows, ignore_index=True)
    summary.to_csv(analysis / "gender_clean_regime_summary.csv", index=False)
    contrast_df.to_csv(analysis / "gender_clean_regime_contrasts.csv", index=False)
    summary.to_csv(thesis / "table16_gender_clean_regime.csv", index=False)
    contrast_df.to_csv(thesis / "table16b_gender_clean_contrasts.csv", index=False)
    show = summary[summary["metric"].isin(["auc", "eo_signed", "eo_within_ee", "eo_std_cc", "cof_05", "cof_02"])]
    print(show.round(3).to_string(index=False))
    print(contrast_df[contrast_df["metric"].isin(["eo_signed", "cof_05", "cof_02", "auc"])].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
