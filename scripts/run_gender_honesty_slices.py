#!/usr/bin/env python3
"""Gender honesty slices for the thesis reframing.

Uses frozen saved scores + analysis_frame. Writes:
  - gender_slices_by_customer.csv
  - gender_slices_oot_regime.csv
  - gender_6m_by_quarter.csv

Also copies into thesis_tables/ for sync_numbers.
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
from src.evaluation.prespecified import point_metrics  # noqa: E402
from src.raw_io import parse_dates  # noqa: E402

MODEL = "xgboost"
WINDOWS = ("train", "oot", "covid")
OOT_REGIME_CUT = config.GENDER_CLEAN_START
HORIZON_6M = 180


def _load_window(window: str) -> pd.DataFrame:
    frame = pd.read_parquet(config.ANALYSIS_DIR / "analysis_frame.parquet")
    part = frame[frame[f"is_{window}"]].reset_index(drop=True)
    scores = pd.read_parquet(config.ANALYSIS_DIR / "scores" / f"{MODEL}__{window}.parquet")
    if len(part) != len(scores):
        raise SystemExit(f"{window}: frame {len(part)} != scores {len(scores)}")
    out = part.copy()
    out["y_score"] = scores["y_score"].to_numpy(dtype=float)
    out["y_true"] = scores["y_true"].to_numpy()
    out["sensitive"] = scores["sensitive"].to_numpy()
    out["amount"] = scores["amount"].to_numpy(dtype=float)
    return out


def _metrics(df: pd.DataFrame, *, y_col: str = "y_true") -> dict:
    y = df[y_col].to_numpy()
    p = df["y_score"].to_numpy(dtype=float)
    s = df["sensitive"].to_numpy()
    a = df["amount"].to_numpy(dtype=float)
    base = point_metrics(y, p, s, a, cof_specs=((0.05, 0.5), (0.02, 0.5)))
    # Signed EO at the same mid-keep threshold.
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    mid_t = base["mid_threshold"]
    if not np.isfinite(mid_t):
        base["mid_eod_signed"] = float("nan")
        base["share_female"] = float("nan")
        return base
    keep = p < mid_t
    good = y == 0
    g0 = good & (s == config.GENDER_MALE)
    g1 = good & (s == config.GENDER_FEMALE)
    if g0.any() and g1.any():
        base["mid_eod_signed"] = float(keep[g1].mean() - keep[g0].mean())
    else:
        base["mid_eod_signed"] = float("nan")
    base["share_female"] = _share_female(s)
    return base


def _share_female(s: np.ndarray) -> float:
    known = (s == config.GENDER_MALE) | (s == config.GENDER_FEMALE)
    return float((s[known] == config.GENDER_FEMALE).mean()) if known.any() else float("nan")


def customer_type_slices() -> pd.DataFrame:
    """New vs returning customers at the window's own half-keep cutoff.

    The lender sets one cutoff for the window; customer types are read off it.
    """
    rows = []
    for window in WINDOWS:
        df = _load_window(window)
        window_m = _metrics(df)
        t = window_m["mid_threshold"]
        for new_val, label in ((True, "new"), (False, "returning"), (None, "all")):
            part = df if new_val is None else df[df["NewCreditCustomer"] == new_val]
            y = part["y_true"].to_numpy()
            p = part["y_score"].to_numpy(dtype=float)
            s = part["sensitive"].to_numpy()
            keep = p < t
            good = y == 0
            g0 = good & (s == config.GENDER_MALE)
            g1 = good & (s == config.GENDER_FEMALE)
            eod = float(keep[g1].mean() - keep[g0].mean()) if g0.any() and g1.any() else float("nan")
            try:
                auc = float(roc_auc_score(y, p))
            except ValueError:
                auc = float("nan")
            rows.append(
                {
                    "model": MODEL,
                    "window": window,
                    "customer_type": label,
                    "n": int(len(part)),
                    "share_of_window": float(len(part) / len(df)),
                    "share_female": _share_female(s),
                    "share_gender_undefined": float(np.mean(~np.isin(s, config.GENDER_LEVELS_PRIMARY))),
                    "default_rate": float(y.mean()),
                    "auc": auc,
                    "mid_threshold": t,
                    "mid_accept_rate": float(keep.mean()),
                    "mid_eod_signed": eod,
                    "mid_eod_abs": abs(eod),
                }
            )
    return pd.DataFrame(rows)


def oot_regime_slices() -> pd.DataFrame:
    df = _load_window("oot")
    loan = pd.to_datetime(df["LoanDate"])
    cut = pd.Timestamp(OOT_REGIME_CUT)
    chunks = {
        "oot_regime_a": df[loan < cut],  # Mar 2019 to 3 Jul 2019 (old recording)
        "oot_regime_b": df[loan >= cut],  # 4 Jul 2019–Feb 2020
        "oot_all": df,
    }
    rows = []
    for name, part in chunks.items():
        m = _metrics(part)
        rows.append(
            {
                "model": MODEL,
                "slice": name,
                "n": m["n"],
                "share_female": m["share_female"],
                "auc": m["auc"],
                "mid_threshold": m["mid_threshold"],
                "mid_accept_rate": m["mid_accept_rate"],
                "mid_eod_signed": m["mid_eod_signed"],
                "mid_eod_abs": m["mid_eod_abs"],
                "cof_0.05_acc50": m["cof_0.05_acc50_cost"],
                "cof_0.02_acc50": m["cof_0.02_acc50_cost"],
            }
        )
    return pd.DataFrame(rows)


def default_6m(df: pd.DataFrame) -> pd.Series:
    report = pd.Timestamp(config.REPORT_AS_OF)
    loan = parse_dates(df["LoanDate"])
    default = parse_dates(df["DefaultDate"])
    eligible = (report - loan).dt.days >= HORIZON_6M
    ttd = (default - loan).dt.days
    return (
        eligible
        & default.notna()
        & (ttd >= 0)
        & (ttd <= HORIZON_6M)
    ).astype(int)


def six_month_by_quarter() -> pd.DataFrame:
    """Quarterly AUC and mid-keep gender EO under a 6-month default label."""
    rows = []
    for window in WINDOWS:
        df = _load_window(window)
        df = df.copy()
        df["y_6m"] = default_6m(df)
        df["quarter"] = pd.PeriodIndex(pd.to_datetime(df["LoanDate"]), freq="Q").astype(str)
        for q, part in df.groupby("quarter"):
            if len(part) < 200:
                continue
            y12 = part["y_true"].to_numpy()
            y6 = part["y_6m"].to_numpy()
            p = part["y_score"].to_numpy(dtype=float)
            s = part["sensitive"].to_numpy()
            try:
                auc12 = float(roc_auc_score(y12, p))
            except ValueError:
                auc12 = float("nan")
            try:
                auc6 = float(roc_auc_score(y6, p)) if y6.min() != y6.max() else float("nan")
            except ValueError:
                auc6 = float("nan")
            grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
            ar = (p[:, None] < grid[None, :]).mean(0)
            mid = int(np.argmin(np.abs(ar - 0.5)))
            keep = p < grid[mid]

            def _eod(y: np.ndarray) -> float:
                good = y == 0
                g0 = good & (s == config.GENDER_MALE)
                g1 = good & (s == config.GENDER_FEMALE)
                if not (g0.any() and g1.any()):
                    return float("nan")
                return float(keep[g1].mean() - keep[g0].mean())

            rows.append(
                {
                    "model": MODEL,
                    "window": window,
                    "quarter": q,
                    "n": int(len(part)),
                    "default_12m": float(y12.mean()),
                    "default_6m": float(y6.mean()),
                    "auc_12m": auc12,
                    "auc_6m": auc6,
                    "mid_eod_signed_12m": _eod(y12),
                    "mid_eod_signed_6m": _eod(y6),
                    "late_no_default": float(
                        ((part["Status"] == "Late") & parse_dates(part["DefaultDate"]).isna()).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"
    thesis.mkdir(parents=True, exist_ok=True)

    cust = customer_type_slices()
    cust.to_csv(analysis / "gender_slices_by_customer.csv", index=False)
    cust.to_csv(thesis / "table13_gender_by_customer.csv", index=False)

    oot = oot_regime_slices()
    oot.to_csv(analysis / "gender_slices_oot_regime.csv", index=False)
    oot.to_csv(thesis / "table13b_gender_oot_regime.csv", index=False)

    six = six_month_by_quarter()
    six.to_csv(analysis / "gender_6m_by_quarter.csv", index=False)
    six.to_csv(thesis / "table13c_gender_6m_quarter.csv", index=False)

    print("Wrote gender honesty slices:")
    print(cust.to_string(index=False))
    print()
    print(oot.to_string(index=False))
    print()
    print(six.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
