#!/usr/bin/env python3
"""Country of residence: book composition, who is kept, and how it shapes the gaps.

Uses the frozen training-window models (saved scores) and each window's own
half-keep cutoff. Writes:
  - country_distribution.csv      window × country: size, default, gender/age mix
  - country_operating_point.csv   model × window × country: keep rates and AUC
  - country_gaps_summary.csv      point + 95% cluster-bootstrap interval
  - country_gaps_contrasts.csv    COVID minus training / out-of-time, paired draws
and copies the first three into thesis_tables/ as table15*.csv.

Gap statistics (keep rate among repayers, group A minus group B, window cutoff):
  residence_eo_fi / _es / _nonee   Finland / Spain / both minus Estonia
  gender_eo_pooled                 women minus men, recorded gender only
  gender_eo_within_ee              same, Estonian loans only
  gender_eo_std_cc                 men reweighted to women's country × customer mix
  young_eo_pooled / _within_ee / _std_cc   under-25 minus 25+, same three views
  *_ee_book                        gap when an Estonia-only book gets its own half-keep cutoff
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
    keep_gap,
    keep_matrix,
    mid_index,
    standardised_gap,
)
from src.evaluation.score_frames import load_window  # noqa: E402

WINDOWS = ("train", "oot", "covid")
MODELS = ("xgboost", "logistic")
BOOT_MODEL = "xgboost"
PAIRS = (("covid", "train"), ("covid", "oot"), ("oot", "train"))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


def distribution(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for window, df in frames.items():
        for country in (*config.COUNTRIES, "all"):
            part = df if country == "all" else df[df["country"] == country]
            if part.empty:
                continue
            known = part["known"]
            rows.append(
                {
                    "window": window,
                    "country": country,
                    "n": int(len(part)),
                    "share_of_window": float(len(part) / len(df)),
                    "n_borrowers": int(part["username"].nunique()),
                    "default_rate": float(part["y"].mean()),
                    "share_new_customer": float(part["new_customer"].mean()),
                    "share_female_recorded": float(part.loc[known, "female"].mean()) if known.any() else float("nan"),
                    "share_gender_undefined": float((~known).mean()),
                    "share_young": float(part["young"].mean()),
                    "median_age": float(part["age"].median()),
                    "mean_amount": float(part["amount"].mean()),
                    "mean_pd_xgboost": float(part["p"].mean()),
                }
            )
    return pd.DataFrame(rows)


def operating_point(model: str, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for window, df in frames.items():
        keep = keep_matrix(df["p"].to_numpy())
        mid = mid_index(keep)
        k = keep[:, mid]
        good = df["y"].to_numpy() == 0
        for country in (*config.COUNTRIES, "all"):
            sel = np.ones(len(df), bool) if country == "all" else (df["country"] == country).to_numpy()
            if not sel.any():
                continue
            rows.append(
                {
                    "model": model,
                    "window": window,
                    "country": country,
                    "threshold": float(config.COST_OF_FAIRNESS_THRESHOLD_GRID[mid]),
                    "n": int(sel.sum()),
                    "keep_rate": float(k[sel].mean()),
                    "keep_rate_repayers": float(k[sel & good].mean()) if (sel & good).any() else float("nan"),
                    "share_of_kept": float(k[sel].sum() / k.sum()),
                    "default_rate_kept": float(df["y"].to_numpy()[sel & k].mean()) if (sel & k).any() else float("nan"),
                    "auc_within": _auc(df["y"].to_numpy()[sel], df["p"].to_numpy()[sel]),
                }
            )
    return pd.DataFrame(rows)


def gap_stats(df: pd.DataFrame) -> dict:
    y = df["y"].to_numpy()
    p = df["p"].to_numpy()
    keep_all = keep_matrix(p)
    k = keep_all[:, mid_index(keep_all)]
    country = df["country"].to_numpy()
    ee = country == "EE"
    fi = country == "FI"
    es = country == "ES"
    female = df["female"].to_numpy()
    male = df["male"].to_numpy()
    young = df["young"].to_numpy()
    cc = df["country_customer"].to_numpy()

    out = {
        "keep_rate": float(k.mean()),
        "auc_all": _auc(y, p),
        "auc_ee": _auc(y[ee], p[ee]),
        "share_ee": float(ee.mean()),
        "share_ee_kept": float(ee[k].mean()) if k.any() else float("nan"),
        "residence_eo_fi": keep_gap(k, y, fi, ee),
        "residence_eo_es": keep_gap(k, y, es, ee),
        "residence_eo_nonee": keep_gap(k, y, ~ee, ee),
        "residence_dp_nonee": float(k[~ee].mean() - k[ee].mean()) if (~ee).any() else float("nan"),
        "gender_eo_pooled": keep_gap(k, y, female, male),
        "gender_eo_within_ee": keep_gap(k, y, female & ee, male & ee),
        "gender_eo_std_country": standardised_gap(k, y, female, male, country),
        "gender_eo_std_cc": standardised_gap(k, y, female, male, cc),
        "young_eo_pooled": keep_gap(k, y, young, ~young),
        "young_eo_within_ee": keep_gap(k, y, young & ee, ~young & ee),
        "young_eo_std_country": standardised_gap(k, y, young, ~young, country),
        "young_eo_std_cc": standardised_gap(k, y, young, ~young, cc),
    }
    if ee.any():
        keep_ee = keep_matrix(p[ee])
        k_ee = keep_ee[:, mid_index(keep_ee)]
        out["gender_eo_ee_book"] = keep_gap(k_ee, y[ee], female[ee], male[ee])
        out["young_eo_ee_book"] = keep_gap(k_ee, y[ee], young[ee], ~young[ee])
    return out


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"
    thesis.mkdir(parents=True, exist_ok=True)

    frames = {m: {w: load_window(m, w) for w in WINDOWS} for m in MODELS}

    dist = distribution(frames[BOOT_MODEL])
    dist.to_csv(analysis / "country_distribution.csv", index=False)
    dist.to_csv(thesis / "table15_country_distribution.csv", index=False)
    print(dist.round(3).to_string(index=False))

    op = pd.concat([operating_point(m, frames[m]) for m in MODELS], ignore_index=True)
    op.to_csv(analysis / "country_operating_point.csv", index=False)
    op.to_csv(thesis / "table15b_country_operating_point.csv", index=False)
    print(op.round(3).to_string(index=False))

    summaries, contrast_rows = [], []
    for model in MODELS:
        if model == BOOT_MODEL:
            points, arrays = cluster_bootstrap(
                frames[model],
                gap_stats,
                n_boot=config.SECONDARY_BOOTSTRAP_N,
                seed=config.SECONDARY_BOOTSTRAP_SEED,
            )
            summaries.append(summarize(points, arrays, group=model))
            contrast_rows.append(contrasts(points, arrays, PAIRS, group=model))
        else:
            points = {w: gap_stats(f) for w, f in frames[model].items()}
            summaries.append(
                pd.DataFrame(
                    [
                        {"group": model, "window": w, "metric": k, "point": v}
                        for w, st in points.items()
                        for k, v in st.items()
                    ]
                )
            )
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(analysis / "country_gaps_summary.csv", index=False)
    summary.to_csv(thesis / "table15c_country_gaps.csv", index=False)
    contrast_df = pd.concat(contrast_rows, ignore_index=True)
    contrast_df.to_csv(analysis / "country_gaps_contrasts.csv", index=False)
    contrast_df.to_csv(thesis / "table15d_country_gap_contrasts.csv", index=False)
    print(summary[summary["group"] == BOOT_MODEL].round(3).to_string(index=False))
    print(contrast_df.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
