#!/usr/bin/env python3
"""Noisy-attribute audit of the gender gap in the sparse recording regime.

Between the 2017Q3 and 2019Q3 breaks the public file records far fewer women
among returning customers than before or after. If the borrower population did
not change, the missing women are recorded as men. The equal-opportunity gap
computed on recorded labels is then a gap between "recorded women" and a male
group that contains some women.

Assumption (stable composition): within each country × customer-type cell, the
true female share in the sparse regime equals the share recorded either after
the second break (clean benchmark) or before the first break (pre-break
benchmark), both read from the raw file. The implied share of recorded men who
are women in cell c is h_c = (b_c − r_c) / (1 − r_c), with b_c the benchmark
share and r_c the recorded share. The scale factor λ multiplies h_c to show how
conclusions change if the assumption over- or under-states the miscoding.

For each window and model, at the window's half-keep cutoff:
  recorded       gap on the recorded labels
  random         hidden women are kept like the recorded men of their cell
  lower / upper  worst case: hidden women are the least / most kept recorded men
                 of their cell (partial identification, Manski-style bounds)
  lambda_star    smallest λ at which the worst-case interval contains zero

Cost-of-fairness outer bounds use, at each cutoff, the smallest and largest
|gap| allowed by the worst-case interval. Writes:
  - gender_noisy_benchmark.csv   female share by cell and recording regime (raw file)
  - gender_noisy_audit.csv       the quantities above, per model × window
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.group_gaps import keep_matrix, loan_utility, mid_index  # noqa: E402
from src.evaluation.score_frames import load_window  # noqa: E402
from src.raw_io import parse_dates, read_raw_csv  # noqa: E402

MODELS = ("xgboost", "logistic")
TARGETS = (0.02, 0.05)
LAMBDAS = np.round(np.arange(0.0, 3.0001, 0.01), 2)
FLOOR = 0.50


def raw_benchmark() -> pd.DataFrame:
    """Recorded female share by country × customer type in each recording regime."""
    raw = read_raw_csv(
        config.RAW_LOAN_CSV,
        usecols=["LoanDate", "Gender", "Country", "NewCreditCustomer"],
        low_memory=False,
    )
    raw["LoanDate"] = parse_dates(raw["LoanDate"])
    raw = raw[(raw["LoanDate"] >= "2015-01-01") & (raw["LoanDate"] < "2021-07-01")]
    raw = raw[raw["Country"].isin(config.COUNTRIES)]
    raw["regime"] = np.select(
        [raw["LoanDate"] < config.GENDER_SPARSE_START, raw["LoanDate"] < config.GENDER_CLEAN_START],
        ["pre_break", "sparse"],
        default="clean",
    )
    raw["customer"] = np.where(raw["NewCreditCustomer"].astype(bool), "new", "returning")
    raw["known"] = raw["Gender"].isin([0, 1])
    rows = []
    for (regime, country, customer), g in raw.groupby(["regime", "Country", "customer"]):
        known = g[g["known"]]
        rows.append(
            {
                "regime": regime,
                "country": country,
                "customer": customer,
                "n": int(len(g)),
                "share_female_recorded": float(known["Gender"].eq(1).mean()) if len(known) else float("nan"),
                "share_undefined": float((~g["known"]).mean()),
            }
        )
    return pd.DataFrame(rows)


def benchmark(raw_bench: pd.DataFrame, regime: str) -> pd.Series:
    """Female share among recorded loans by country × customer cell in one regime."""
    part = raw_bench[raw_bench["regime"] == regime]
    return pd.Series(
        part["share_female_recorded"].to_numpy(),
        index=part["country"] + "_" + part["customer"],
    )


def _gap_curves(df: pd.DataFrame, bench: pd.Series, lam: float, keep: np.ndarray):
    """Recorded, random-miscoding, and worst-case gap at every cutoff."""
    y = df["y"].to_numpy()
    good = (y == 0) & df["known"].to_numpy()
    female = df["female"].to_numpy()
    male = df["male"].to_numpy()
    cells = df["country_customer"].to_numpy()
    kf = keep.astype(float)

    nf = nm = 0.0
    kF = np.zeros(keep.shape[1])
    kM = np.zeros(keep.shape[1])
    H = 0.0
    k_rand = np.zeros(keep.shape[1])
    k_lo = np.zeros(keep.shape[1])
    k_hi = np.zeros(keep.shape[1])
    for cell in np.unique(cells):
        in_cell = cells == cell
        known_cell = in_cell & df["known"].to_numpy()
        r_c = float(female[known_cell].mean()) if known_cell.any() else 0.0
        b_c = float(bench.get(cell, r_c))
        h_c = 0.0
        if b_c > r_c and r_c < 1.0:
            h_c = min(1.0, lam * (b_c - r_c) / (1.0 - r_c))
        f_rep = good & in_cell & female
        m_rep = good & in_cell & male
        n_f, n_m = float(f_rep.sum()), float(m_rep.sum())
        k_f = kf[f_rep].sum(axis=0)
        k_m = kf[m_rep].sum(axis=0)
        h = h_c * n_m
        nf += n_f
        nm += n_m
        kF += k_f
        kM += k_m
        H += h
        if n_m > 0:
            k_rand += h * k_m / n_m
            k_lo += np.maximum(0.0, h - (n_m - k_m))
            k_hi += np.minimum(h, k_m)

    def gap(k_hidden):
        return (kF + k_hidden) / (nf + H) - (kM - k_hidden) / (nm - H)

    recorded = kF / nf - kM / nm
    return {
        "recorded": recorded,
        "random": gap(k_rand),
        "lower": gap(k_lo),
        "upper": gap(k_hi),
        "hidden_share_of_recorded_men": H / nm if nm else float("nan"),
        "implied_female_share_repayers": (nf + H) / (nf + nm) if (nf + nm) else float("nan"),
        "recorded_female_share_repayers": nf / (nf + nm) if (nf + nm) else float("nan"),
    }


def _cof(value: np.ndarray, ok: np.ndarray, abs_gap: np.ndarray, target: float) -> float:
    best = float(np.max(value[ok]))
    fair = ok & (abs_gap <= target + 1e-12)
    if not fair.any():
        return float("nan")
    return best - float(np.max(value[fair]))


def audit(model: str, window: str, df: pd.DataFrame, bench: pd.Series) -> dict:
    keep = keep_matrix(df["p"].to_numpy())
    mid = mid_index(keep)
    keep_rate = keep.mean(axis=0)
    u = loan_utility(df["p"].to_numpy(), df["amount"].to_numpy())
    n_kept = keep.sum(axis=0)
    value = np.divide((keep * u[:, None]).sum(axis=0), n_kept, out=np.full(keep.shape[1], np.nan), where=n_kept > 0)
    ok = (keep_rate >= FLOOR) & np.isfinite(value)

    base = _gap_curves(df, bench, 1.0, keep)
    row = {
        "model": model,
        "window": window,
        "n": int(len(df)),
        "threshold": float(config.COST_OF_FAIRNESS_THRESHOLD_GRID[mid]),
        "keep_rate": float(keep_rate[mid]),
        "recorded_female_share_repayers": base["recorded_female_share_repayers"],
        "implied_female_share_repayers": base["implied_female_share_repayers"],
        "hidden_share_of_recorded_men": base["hidden_share_of_recorded_men"],
        "gap_recorded": float(base["recorded"][mid]),
        "gap_random": float(base["random"][mid]),
        "gap_lower": float(base["lower"][mid]),
        "gap_upper": float(base["upper"][mid]),
    }

    lam_star = float("nan")
    for lam in LAMBDAS:
        c = _gap_curves(df, bench, float(lam), keep)
        if c["lower"][mid] <= 0.0 <= c["upper"][mid]:
            lam_star = float(lam)
            break
    row["lambda_star"] = lam_star

    lo, hi = base["lower"], base["upper"]
    min_abs = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    max_abs = np.maximum(np.abs(lo), np.abs(hi))
    for target in TARGETS:
        tag = f"{target:.2f}".replace("0.", "")
        for label, abs_gap in (
            ("recorded", np.abs(base["recorded"])),
            ("random", np.abs(base["random"])),
            ("optimistic", min_abs),
            ("pessimistic", max_abs),
        ):
            row[f"cof_{tag}_{label}"] = _cof(value, ok, abs_gap, target)
    return row


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"

    raw_bench = raw_benchmark()
    raw_bench.to_csv(analysis / "gender_noisy_benchmark.csv", index=False)
    raw_bench.to_csv(thesis / "table17_gender_noisy_benchmark.csv", index=False)
    print(raw_bench.round(3).to_string(index=False))

    rows = []
    for model in MODELS:
        oot = load_window(model, "oot")
        windows = {
            "train": load_window(model, "train"),
            "oot_sparse": oot[~oot["clean"]].reset_index(drop=True),
            "oot_clean": oot[oot["clean"]].reset_index(drop=True),
            "covid": load_window(model, "covid"),
        }
        for regime in ("clean", "pre_break"):
            bench = benchmark(raw_bench, regime)
            for window, df in windows.items():
                rows.append({"benchmark": regime, **audit(model, window, df, bench)})
    out = pd.DataFrame(rows)
    out.to_csv(analysis / "gender_noisy_audit.csv", index=False)
    out.to_csv(thesis / "table17b_gender_noisy_audit.csv", index=False)
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
