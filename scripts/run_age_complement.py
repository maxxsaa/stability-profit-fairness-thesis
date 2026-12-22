#!/usr/bin/env python3
"""Age complement metrics for the elevated Results section.

Writes:
  - age_young_by_window.csv
  - age_young_within_gender.csv
  - age_young_by_customer.csv
  - age_young_cof.csv

Copies into thesis_tables/ as table14*.csv.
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
from src.evaluation.age_bands import assign_age_band  # noqa: E402
from src.metrics import get_profit_metric  # noqa: E402

MODEL = "xgboost"
WINDOWS = ("train", "oot", "covid")
COF_TARGETS = (0.05, 0.10, 0.20)
YOUNG = "under_25"


def _load(window: str, *, oof: bool = False) -> pd.DataFrame:
    frame = pd.read_parquet(config.ANALYSIS_DIR / "analysis_frame.parquet")
    part = frame[frame[f"is_{window}"]].reset_index(drop=True)
    name = f"{MODEL}__oof__train.parquet" if oof else f"{MODEL}__{window}.parquet"
    scores = pd.read_parquet(config.ANALYSIS_DIR / "scores" / name)
    if len(part) != len(scores):
        raise SystemExit(f"{window}: frame {len(part)} != scores {len(scores)}")
    out = part.copy()
    out["y_score"] = scores["y_score"].to_numpy(dtype=float)
    out["y_true"] = scores["y_true"].to_numpy()
    out["sensitive"] = scores["sensitive"].to_numpy()
    out["amount"] = scores["amount"].to_numpy(dtype=float)
    out["band"] = assign_age_band(out["Age"].to_numpy())
    out["young"] = out["band"] == YOUNG
    return out


def _mid_keep_metrics(df: pd.DataFrame) -> dict:
    y = df["y_true"].to_numpy()
    p = df["y_score"].to_numpy(dtype=float)
    young = df["young"].to_numpy()
    band = df["band"].to_numpy()
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    accept = p[:, None] < grid[None, :]
    ar = accept.mean(0)
    mid = int(np.argmin(np.abs(ar - 0.5)))
    keep = accept[:, mid]
    good = y == 0

    rates = {}
    for _, _, name in config.AGE_BANDS:
        g = good & (band == name)
        rates[name] = float(keep[g].mean()) if g.any() else float("nan")
    vals = np.array([rates[n] for _, _, n in config.AGE_BANDS], dtype=float)

    eod_young = float("nan")
    dp_young = float("nan")
    if (good & young).any() and (good & ~young).any():
        eod_young = float(keep[good & young].mean() - keep[good & ~young].mean())
    if young.any() and (~young).any():
        dp_young = float(keep[young].mean() - keep[~young].mean())

    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")

    return {
        "n": int(len(df)),
        "n_young": int(young.sum()),
        "n_young_good": int((good & young).sum()),
        "share_young": float(young.mean()),
        "auc": auc,
        "mid_threshold": float(grid[mid]),
        "mid_accept_rate": float(ar[mid]),
        "eod_young": eod_young,
        "dp_young": dp_young,
        "eo_max_min": float(np.nanmax(vals) - np.nanmin(vals)),
        "default_young": float(y[young].mean()) if young.any() else float("nan"),
        "default_rest": float(y[~young].mean()) if (~young).any() else float("nan"),
        "mean_p_young": float(p[young].mean()) if young.any() else float("nan"),
        "mean_p_rest": float(p[~young].mean()) if (~young).any() else float("nan"),
        **{f"eo_{k}": v for k, v in rates.items()},
    }


def _cof_young(df: pd.DataFrame) -> dict:
    y = df["y_true"].to_numpy()
    p = df["y_score"].to_numpy(dtype=float)
    a = df["amount"].to_numpy(dtype=float)
    young = df["young"].to_numpy()
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    profit = get_profit_metric(config.PRIMARY_PROFIT_METRIC)
    u = profit.per_loan_utility(p, a)
    accept = p[:, None] < grid[None, :]
    ar = accept.mean(0)
    n_acc = accept.sum(0)
    profit_mean = np.divide(
        (u[:, None] * accept).sum(0),
        n_acc,
        out=np.full(grid.shape, np.nan),
        where=n_acc > 0,
    )
    good = y == 0
    eod = np.abs(accept[good & young].mean(0) - accept[good & ~young].mean(0))
    vol = ar >= 0.5
    score = np.where(vol, profit_mean, -np.inf)
    best_i = int(np.nanargmax(score))
    best = float(profit_mean[best_i])
    out = {"n": int(len(df)), "best_keep": float(ar[best_i])}
    mid = int(np.argmin(np.abs(ar - 0.5)))
    out["mid_eod_abs_young"] = float(eod[mid])
    for target in COF_TARGETS:
        feas = vol & np.isfinite(eod) & (eod <= target)
        if np.any(feas):
            j = int(np.nanargmax(np.where(feas, profit_mean, -np.inf)))
            out[f"cof_{target:.2f}_acc50"] = best - float(profit_mean[j])
            out[f"fair_keep_{target:.2f}"] = float(ar[j])
            out[f"feasible_{target:.2f}"] = True
        else:
            out[f"cof_{target:.2f}_acc50"] = float("nan")
            out[f"fair_keep_{target:.2f}"] = float("nan")
            out[f"feasible_{target:.2f}"] = False
    return out


def by_window() -> pd.DataFrame:
    rows = []
    for window in WINDOWS:
        m = _mid_keep_metrics(_load(window))
        m["model"] = MODEL
        m["window"] = window
        m["scores"] = "frozen"
        rows.append(m)
    m = _mid_keep_metrics(_load("train", oof=True))
    m["model"] = MODEL
    m["window"] = "train"
    m["scores"] = "out_of_fold"
    rows.append(m)
    return pd.DataFrame(rows)


def within_gender() -> pd.DataFrame:
    """Young EO inside each gender at the *window* mid-keep cutoff (not re-tuned)."""
    rows = []
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    for window in WINDOWS:
        df = _load(window)
        p = df["y_score"].to_numpy(dtype=float)
        ar = (p[:, None] < grid[None, :]).mean(0)
        mid_t = float(grid[int(np.argmin(np.abs(ar - 0.5)))])
        keep = p < mid_t
        y = df["y_true"].to_numpy()
        young = df["young"].to_numpy()
        sens = df["sensitive"].to_numpy()
        good = y == 0
        for g, name in ((config.GENDER_MALE, "male"), (config.GENDER_FEMALE, "female")):
            m = sens == g
            g_young = good & m & young
            g_rest = good & m & ~young
            eod = float(keep[g_young].mean() - keep[g_rest].mean()) if g_young.any() and g_rest.any() else float("nan")
            rows.append(
                {
                    "model": MODEL,
                    "window": window,
                    "gender": name,
                    "n": int(m.sum()),
                    "n_young_good": int(g_young.sum()),
                    "mid_threshold": mid_t,
                    "eod_young": eod,
                    "eo_under_25": float(keep[g_young].mean()) if g_young.any() else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def by_customer() -> pd.DataFrame:
    """Young vs older among new and returning customers at the window cutoff."""
    rows = []
    for window in WINDOWS:
        df = _load(window)
        mid_t = _mid_keep_metrics(df)["mid_threshold"]
        keep_all = df["y_score"].to_numpy(dtype=float) < mid_t
        for new_val, label in ((True, "new"), (False, "returning")):
            sel = (df["NewCreditCustomer"] == new_val).to_numpy()
            y = df["y_true"].to_numpy()[sel]
            young = df["young"].to_numpy()[sel]
            keep = keep_all[sel]
            good = y == 0
            gy, gr = good & young, good & ~young
            rows.append(
                {
                    "model": MODEL,
                    "window": window,
                    "customer_type": label,
                    "n": int(sel.sum()),
                    "n_young": int(young.sum()),
                    "share_young": float(young.mean()),
                    "mid_threshold": mid_t,
                    "keep_rate": float(keep.mean()),
                    "eod_young": float(keep[gy].mean() - keep[gr].mean()) if gy.any() and gr.any() else float("nan"),
                    "eo_under_25": float(keep[gy].mean()) if gy.any() else float("nan"),
                    "default_young": float(y[young].mean()) if young.any() else float("nan"),
                    "default_rest": float(y[~young].mean()) if (~young).any() else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def cof_table() -> pd.DataFrame:
    rows = []
    for window in WINDOWS:
        c = _cof_young(_load(window))
        c["model"] = MODEL
        c["window"] = window
        rows.append(c)
    return pd.DataFrame(rows)


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"
    thesis.mkdir(parents=True, exist_ok=True)

    w = by_window()
    w.to_csv(analysis / "age_young_by_window.csv", index=False)
    w.to_csv(thesis / "table14_age_young_by_window.csv", index=False)

    g = within_gender()
    g.to_csv(analysis / "age_young_within_gender.csv", index=False)
    g.to_csv(thesis / "table14b_age_young_within_gender.csv", index=False)

    c = by_customer()
    c.to_csv(analysis / "age_young_by_customer.csv", index=False)
    c.to_csv(thesis / "table14c_age_young_by_customer.csv", index=False)

    cof = cof_table()
    cof.to_csv(analysis / "age_young_cof.csv", index=False)
    cof.to_csv(thesis / "table14d_age_young_cof.csv", index=False)

    print(w.round(3).to_string(index=False))
    print()
    print(g.round(3).to_string(index=False))
    print()
    print(c.round(3).to_string(index=False))
    print()
    print(cof.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
