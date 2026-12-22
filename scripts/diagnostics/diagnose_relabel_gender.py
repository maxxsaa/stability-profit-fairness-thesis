#!/usr/bin/env python3
"""Partial gender relabel for Estonian and Finnish repeat borrowers.

A sparse-period loan recorded as male is counted as female when the same
UserName has a female code in the clean period, or, if they have no clean
loan, in the pre-break period. Spain is left out of the gap. The cutoff is
the full-book half-keep cutoff of the existing gradient-boosting scores.
People with no second code keep the recorded label.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.group_gaps import keep_gap, keep_matrix, mid_index  # noqa: E402
from src.evaluation.score_frames import load_window  # noqa: E402
from src.raw_io import parse_dates, read_raw_csv  # noqa: E402

OUT = config.ANALYSIS_DIR / "diagnostics"


def _modal(codes: pd.Series):
    known = codes[codes.isin([config.GENDER_MALE, config.GENDER_FEMALE])]
    if known.empty or known.nunique() > 1:
        return None
    return int(known.iloc[0])


def trusted_gender() -> pd.Series:
    raw = read_raw_csv(
        config.RAW_LOAN_CSV,
        usecols=["UserName", "Gender", "LoanDate", "Country"],
        low_memory=False,
    )
    raw["LoanDate"] = parse_dates(raw["LoanDate"])
    raw = raw[raw["Country"].isin(["EE", "FI"]) & raw["LoanDate"].notna()]
    raw = raw[(raw["LoanDate"] >= "2015-01-01") & (raw["LoanDate"] < "2021-07-01")]
    raw["regime"] = np.where(
        raw["LoanDate"] < config.GENDER_SPARSE_START,
        "pre_break",
        np.where(raw["LoanDate"] >= config.GENDER_CLEAN_START, "clean", "sparse"),
    )
    rows = []
    for (user, regime), g in raw.groupby(["UserName", "regime"], sort=False):
        if regime == "sparse":
            continue
        code = _modal(g["Gender"])
        if code is None:
            continue
        rows.append({"UserName": user, "regime": regime, "code": code})
    wide = pd.DataFrame(rows).pivot(index="UserName", columns="regime", values="code")
    for col in ("pre_break", "clean"):
        if col not in wide.columns:
            wide[col] = np.nan
    trusted = wide["clean"].copy()
    use_pre = trusted.isna() & wide["pre_break"].notna()
    trusted = trusted.where(~use_pre, wide["pre_break"])
    both = wide["clean"].notna() & wide["pre_break"].notna() & (wide["clean"] != wide["pre_break"])
    trusted = trusted.where(~both, np.nan)
    trusted.name = "trusted"
    return trusted


def _gap_row(df: pd.DataFrame, keep: np.ndarray, mask: np.ndarray, female: np.ndarray, male: np.ndarray) -> dict:
    sub = mask & (female | male)
    return {
        "n_known": int(sub.sum()),
        "n_female": int((mask & female).sum()),
        "n_male": int((mask & male).sum()),
        "eo": keep_gap(keep, df["y"].to_numpy(), mask & female, mask & male),
    }


def main() -> None:
    trusted = trusted_gender()
    rows = []
    for window in ("train", "oot", "covid"):
        df = load_window("xgboost", window)
        df["trusted"] = df["username"].map(trusted)
        sparse = (df["loan_date"] >= np.datetime64(config.GENDER_SPARSE_START)) & (
            df["loan_date"] < np.datetime64(config.GENDER_CLEAN_START)
        )
        ee_fi = df["country"].isin(["EE", "FI"]).to_numpy()
        relabel = (
            ee_fi
            & sparse.to_numpy()
            & df["male"].to_numpy()
            & df["trusted"].eq(config.GENDER_FEMALE).to_numpy()
        )
        female = df["female"].to_numpy().copy()
        male = df["male"].to_numpy().copy()
        female_rel = female.copy()
        male_rel = male.copy()
        female_rel[relabel] = True
        male_rel[relabel] = False
        scored = keep_matrix(df["p"].to_numpy())
        keep = scored[:, mid_index(scored)]
        # The chapter sets the out-of-time sparse cutoff on that period alone.
        if window == "oot":
            period = scored[sparse.to_numpy()]
            period_keep = np.zeros(len(df), dtype=bool)
            period_keep[np.flatnonzero(sparse.to_numpy())] = period[:, mid_index(period)]
            for name, mask in {
                "EE_FI": ee_fi & sparse.to_numpy(),
                "EE": (df["country"] == "EE").to_numpy() & sparse.to_numpy(),
            }.items():
                before = _gap_row(df, period_keep, mask, female, male)
                after = _gap_row(df, period_keep, mask, female_rel, male_rel)
                men = mask & male
                rows.append(
                    {
                        "window": "oot_sparse_period_cutoff",
                        "slice": name,
                        "n_relabelled": int((relabel & mask).sum()),
                        "n_recorded_men": int(men.sum()),
                        "share_men_relabelled": float(relabel[men].mean()) if men.any() else float("nan"),
                        "eo_recorded": before["eo"],
                        "eo_relabelled": after["eo"],
                        "n_known": before["n_known"],
                        "n_female_recorded": before["n_female"],
                        "n_female_relabelled": after["n_female"],
                    }
                )
        slices = {
            "EE_FI": ee_fi,
            "EE": (df["country"] == "EE").to_numpy(),
            "FI": (df["country"] == "FI").to_numpy(),
        }
        if window == "oot":
            slices["EE_FI_sparse"] = ee_fi & sparse.to_numpy()
            slices["EE_sparse"] = (df["country"] == "EE").to_numpy() & sparse.to_numpy()
        for name, mask in slices.items():
            before = _gap_row(df, keep, mask, female, male)
            after = _gap_row(df, keep, mask, female_rel, male_rel)
            men = mask & male
            rows.append(
                {
                    "window": window,
                    "slice": name,
                    "n_relabelled": int((relabel & mask).sum()),
                    "n_recorded_men": int(men.sum()),
                    "share_men_relabelled": float(relabel[men].mean()) if men.any() else float("nan"),
                    "eo_recorded": before["eo"],
                    "eo_relabelled": after["eo"],
                    "n_known": before["n_known"],
                    "n_female_recorded": before["n_female"],
                    "n_female_relabelled": after["n_female"],
                }
            )
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "gender_relabel_gap.csv"
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    print("wrote", path)
    ceiling = missing_women_ceiling()
    ceiling_path = OUT / "gender_missing_ceiling.csv"
    ceiling.to_csv(ceiling_path, index=False)
    print(ceiling.to_string(index=False))
    print("wrote", ceiling_path)


def missing_women_ceiling() -> pd.DataFrame:
    """People recorded male in the sparse period, minus those male again later.

    A later male code is a true man under the same hypothesis as the relabel,
    so he is not a missing woman. The remainder is a ceiling, not a count.
    """
    raw = read_raw_csv(
        config.RAW_LOAN_CSV,
        usecols=["UserName", "Gender", "LoanDate", "Country"],
        low_memory=False,
    )
    raw["LoanDate"] = parse_dates(raw["LoanDate"])
    raw = raw[raw["Country"].isin(["EE", "FI"]) & raw["LoanDate"].notna()]
    raw = raw[(raw["LoanDate"] >= "2015-01-01") & (raw["LoanDate"] < "2021-07-01")]
    raw["regime"] = np.where(
        raw["LoanDate"] < config.GENDER_SPARSE_START,
        "pre_break",
        np.where(raw["LoanDate"] >= config.GENDER_CLEAN_START, "clean", "sparse"),
    )
    rows = []
    for (user, regime), g in raw.groupby(["UserName", "regime"], sort=False):
        known = g.loc[g["Gender"].isin([config.GENDER_MALE, config.GENDER_FEMALE]), "Gender"]
        if known.empty:
            tag = "none"
        elif known.nunique() > 1:
            tag = "conflict"
        else:
            tag = "female" if int(known.iloc[0]) == config.GENDER_FEMALE else "male"
        rows.append({"UserName": user, "regime": regime, "code": tag})
    wide = pd.DataFrame(rows).pivot(index="UserName", columns="regime", values="code")
    for col in ("pre_break", "sparse", "clean"):
        if col not in wide.columns:
            wide[col] = np.nan
    country = raw.groupby("UserName")["Country"].agg(lambda s: s.mode().iloc[0])
    wide["country"] = wide.index.map(country)
    base = wide[wide["sparse"].eq("male")]
    out_rows = []
    slices = {
        "EE": base["country"].eq("EE"),
        "FI": base["country"].eq("FI"),
        "EE_FI": base["country"].isin(["EE", "FI"]),
    }
    for name, mask in slices.items():
        part = base.loc[mask]
        n = int(len(part))
        true_men = int(part["clean"].eq("male").sum())
        identified = int(part["clean"].eq("female").sum())
        no_clean = part["clean"].isna() | part["clean"].eq("none")
        pre_male = int((no_clean & part["pre_break"].eq("male")).sum())
        ceiling = n - true_men
        ceiling_also_pre = ceiling - pre_male
        out_rows.append(
            {
                "slice": name,
                "recorded_men": n,
                "true_men_clean": true_men,
                "identified_women": identified,
                "ceiling": ceiling,
                "ceiling_share": ceiling / n if n else float("nan"),
                "unresolved": ceiling - identified,
                "pre_break_men_excluded": pre_male,
                "ceiling_excluding_pre_break_men": ceiling_also_pre,
            }
        )
    return pd.DataFrame(out_rows)


if __name__ == "__main__":
    main()
