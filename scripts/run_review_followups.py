#!/usr/bin/env python3
"""Follow-up analyses requested in the substantive thesis review (Q1-Q10).

All analyses use existing saved scores and the analysis frame unless a
question explicitly asks for a refit (Q9, the retraining-lag check).  Outputs
are written under outputs/analysis/followups/.

Usage:
    python scripts/run_review_followups.py            # all questions
    python scripts/run_review_followups.py --only q1,q5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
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
from src.evaluation.score_frames import enrich, load_window  # noqa: E402
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.models import get_model  # noqa: E402
from src.raw_io import parse_dates  # noqa: E402

ANALYSIS = config.ANALYSIS_DIR
OUT = ANALYSIS / "followups"
OUT.mkdir(parents=True, exist_ok=True)
GRID = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
WINDOWS = ("train", "oot", "covid")
MODELS = ("xgboost", "logistic")
POLICIES = ("frozen", "train_plus_oot", "oot_only")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _auc(y: np.ndarray, p: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


def _mid_keep(p: np.ndarray) -> np.ndarray:
    keep = keep_matrix(p)
    return keep[:, mid_index(keep)]


def _per_kept(values: np.ndarray, keep: np.ndarray) -> float:
    return float(values[keep].mean()) if keep.any() else float("nan")


def load_policy_window(model: str, window: str, policy: str) -> pd.DataFrame:
    if policy == "frozen":
        return load_window(model, window)
    path = ANALYSIS / "scores" / f"{model}__adapt_{policy}__{window}.parquet"
    return enrich(pd.read_parquet(path))


def _aligned_frame(model: str, window: str, policy: str, reference: pd.DataFrame) -> pd.DataFrame:
    frame = load_policy_window(model, window, policy)
    if len(frame) != len(reference):
        raise RuntimeError(f"{model}/{window}/{policy}: row count mismatch")
    for col in ("y", "username", "loan_date"):
        if not np.array_equal(frame[col].to_numpy(), reference[col].to_numpy()):
            raise RuntimeError(f"{model}/{window}/{policy}: {col} not aligned")
    return frame


def paired_auc_bootstrap(
    df: pd.DataFrame,
    p_cols: list[str],
    *,
    n_boot: int = 500,
    seed: int = 7,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Borrower-cluster bootstrap for AUC of several score columns on one frame."""
    y = df["y"].to_numpy()
    users = df["username"].astype(str).to_numpy()
    uniq = pd.unique(users)
    codes = pd.Index(uniq).get_indexer(users)
    points = {c: _auc(y, df[c].to_numpy()) for c in p_cols}
    draws: dict[str, list[float]] = {c: [] for c in p_cols}
    rng = np.random.default_rng(seed)
    n = len(uniq)
    row_idx = np.arange(len(df))
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        idx = np.repeat(row_idx, counts[codes])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for c in p_cols:
            draws[c].append(_auc(yy, df[c].to_numpy()[idx]))
    arrays = {c: np.asarray(v, dtype=float) for c, v in draws.items()}
    return points, arrays


def _ci(values: np.ndarray) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(v, [0.025, 0.975])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Q1: retraining through the country and age lenses
# ---------------------------------------------------------------------------

def q1() -> pd.DataFrame:
    summaries, contrast_rows = [], []
    for model in MODELS:
        reference = load_policy_window(model, "covid", "frozen")
        frames = {
            "frozen": reference,
            **{
                pol: _aligned_frame(model, "covid", pol, reference)
                for pol in ("train_plus_oot", "oot_only")
            },
        }

        def stat(df: pd.DataFrame) -> dict:
            y = df["y"].to_numpy()
            p = df["p"].to_numpy()
            a = df["amount"].to_numpy()
            keep = keep_matrix(p)
            k = keep[:, mid_index(keep)]
            ee = df["ee"].to_numpy()
            young = df["young"].to_numpy()
            u = loan_utility(p, a)
            cy = cost_of_fairness(keep, y, u, young, ~young, target=0.05, floor=0.50)
            cr = cost_of_fairness(keep, y, u, ~ee, ee, target=0.05, floor=0.50)
            return {
                "auc": _auc(y, p),
                "keep_rate": float(k.mean()),
                "residence_eo": keep_gap(k, y, ~ee, ee),
                "young_eo_within_ee": keep_gap(k, y, young & ee, ~young & ee),
                "young_eo_pooled": keep_gap(k, y, young, ~young),
                "young_cof_05": cy["cost"],
                "young_cof_05_fair_keep": cy["fair_keep"],
                "residence_cof_05": cr["cost"],
                "residence_cof_05_fair_keep": cr["fair_keep"],
                "expected_profit_per_kept": _per_kept(u, k),
            }

        points, arrays = cluster_bootstrap(
            frames,
            stat,
            n_boot=config.SECONDARY_BOOTSTRAP_N,
            seed=config.SECONDARY_BOOTSTRAP_SEED,
        )
        s = summarize(points, arrays, group=model).rename(columns={"window": "policy"})
        summaries.append(s)
        c = contrasts(
            points,
            arrays,
            (("train_plus_oot", "frozen"), ("oot_only", "frozen"), ("oot_only", "train_plus_oot")),
            group=model,
        )
        contrast_rows.append(c)

    summary = pd.concat(summaries, ignore_index=True)
    contrast_df = pd.concat(contrast_rows, ignore_index=True)
    summary.to_csv(OUT / "q1_retrain_lenses_summary.csv", index=False)
    contrast_df.to_csv(OUT / "q1_retrain_lenses_contrasts.csv", index=False)
    show = summary[summary["metric"].isin(
        ["residence_eo", "young_eo_within_ee", "young_cof_05", "young_cof_05_fair_keep",
         "residence_cof_05", "auc", "expected_profit_per_kept"]
    )]
    print("\n=== Q1 retraining through country and age lenses ===")
    print(show.round(3).to_string(index=False))
    print("\nPairwise contrasts (key metrics):")
    show_c = contrast_df[contrast_df["metric"].isin(
        ["residence_eo", "young_eo_within_ee", "young_cof_05", "auc", "expected_profit_per_kept"]
    )]
    print(show_c.round(3).to_string(index=False))
    return summary


# ---------------------------------------------------------------------------
# Q2: borrower-memory split
# ---------------------------------------------------------------------------

def q2() -> pd.DataFrame:
    af = pd.read_parquet(ANALYSIS / "analysis_frame.parquet")
    users = {
        w: set(af.loc[af[f"is_{w}"], config.USERNAME_COL].astype(str))
        for w in WINDOWS
    }
    rows = []

    for model in MODELS:
        # Frozen model: OOT and COVID split by whether the borrower appeared in training.
        for window in ("oot", "covid"):
            df = load_window(model, window).copy()
            df["p_frozen"] = df["p"].to_numpy()
            df["seen_train"] = df["username"].astype(str).isin(users["train"]).to_numpy()
            for subgroup, sel in (
                ("all", np.ones(len(df), bool)),
                ("seen_in_training", df["seen_train"].to_numpy()),
                ("unseen_in_training", ~df["seen_train"].to_numpy()),
            ):
                part = df.loc[sel].reset_index(drop=True)
                if part.empty:
                    continue
                points, arrays = paired_auc_bootstrap(part, ["p_frozen"], n_boot=500, seed=7)
                lo, hi = _ci(arrays["p_frozen"])
                rows.append(
                    {
                        "model": model,
                        "evaluation_window": window,
                        "policy": "frozen",
                        "retrain_set": "train",
                        "subgroup": subgroup,
                        "n_loans": int(len(part)),
                        "n_borrowers": int(part["username"].nunique()),
                        "default_rate": float(part["y"].mean()),
                        "auc_frozen": points["p_frozen"],
                        "auc_policy": points["p_frozen"],
                        "gain_vs_frozen": 0.0,
                        "gain_lo": 0.0,
                        "gain_hi": 0.0,
                        "auc_lo": lo,
                        "auc_hi": hi,
                    }
                )

        # Retrained models on COVID, split by seen/unseen in the retraining set.
        ref = load_window(model, "covid").copy()
        ref["p_frozen"] = ref["p"].to_numpy()
        for policy, retrain_set, seen_users in (
            ("train_plus_oot", "train+oot", users["train"] | users["oot"]),
            ("oot_only", "oot", users["oot"]),
        ):
            frame = _aligned_frame(model, "covid", policy, ref).copy()
            frame["p_frozen"] = ref["p_frozen"].to_numpy()
            frame["p_policy"] = frame["p"].to_numpy()
            frame["seen_retrain"] = frame["username"].astype(str).isin(seen_users).to_numpy()
            for subgroup, sel in (
                ("all", np.ones(len(frame), bool)),
                ("seen_in_retrain", frame["seen_retrain"].to_numpy()),
                ("unseen_in_retrain", ~frame["seen_retrain"].to_numpy()),
            ):
                part = frame.loc[sel].reset_index(drop=True)
                if part.empty:
                    continue
                points, arrays = paired_auc_bootstrap(
                    part, ["p_frozen", "p_policy"], n_boot=500, seed=7
                )
                gain = arrays["p_policy"] - arrays["p_frozen"]
                lo, hi = _ci(gain)
                rows.append(
                    {
                        "model": model,
                        "evaluation_window": "covid",
                        "policy": policy,
                        "retrain_set": retrain_set,
                        "subgroup": subgroup,
                        "n_loans": int(len(part)),
                        "n_borrowers": int(part["username"].nunique()),
                        "default_rate": float(part["y"].mean()),
                        "auc_frozen": points["p_frozen"],
                        "auc_policy": points["p_policy"],
                        "gain_vs_frozen": points["p_policy"] - points["p_frozen"],
                        "gain_lo": lo,
                        "gain_hi": hi,
                        "auc_lo": _ci(arrays["p_policy"])[0],
                        "auc_hi": _ci(arrays["p_policy"])[1],
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "q2_borrower_memory_split.csv", index=False)
    print("\n=== Q2 borrower-memory split ===")
    print(out.round(3).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Q3: frozen-cutoff test
# ---------------------------------------------------------------------------

def _training_cutoffs(df: pd.DataFrame) -> dict[str, dict]:
    y = df["y"].to_numpy()
    p = df["p"].to_numpy()
    a = df["amount"].to_numpy()
    keep = keep_matrix(p)
    u = loan_utility(p, a)
    ee = df["ee"].to_numpy()
    young = df["young"].to_numpy()
    half_t = float(GRID[mid_index(keep)])
    cy = cost_of_fairness(keep, y, u, young, ~young, target=0.05, floor=0.50)
    cr = cost_of_fairness(keep, y, u, ~ee, ee, target=0.05, floor=0.50)

    # A single cutoff meeting both 0.05 targets if one exists.
    good = y == 0
    res_gap = keep[good & ~ee].mean(axis=0) - keep[good & ee].mean(axis=0)
    young_gap = keep[good & young].mean(axis=0) - keep[good & ~young].mean(axis=0)
    keep_rate = keep.mean(axis=0)
    n_kept = keep.sum(axis=0)
    profit = np.divide(
        (u[:, None] * keep).sum(axis=0), n_kept,
        out=np.full_like(keep_rate, np.nan), where=n_kept > 0,
    )
    feasible = (keep_rate >= 0.50) & (np.abs(res_gap) <= 0.05) & (np.abs(young_gap) <= 0.05)
    joint = None
    if feasible.any():
        j = int(np.flatnonzero(feasible)[np.argmax(profit[feasible])])
        joint = {
            "threshold": float(GRID[j]),
            "train_keep": float(keep_rate[j]),
            "train_residence_gap": float(res_gap[j]),
            "train_young_gap": float(young_gap[j]),
        }
    return {
        "half_keep": {
            "threshold": half_t,
            "train_keep": float(keep[:, mid_index(keep)].mean()),
        },
        "young_05": {
            "threshold": float(cy["fair_threshold"]),
            "train_keep": float(cy["fair_keep"]),
            "train_gap": float(cy["fair_gap"]),
        },
        "residence_05": {
            "threshold": float(cr["fair_threshold"]),
            "train_keep": float(cr["fair_keep"]),
            "train_gap": float(cr["fair_gap"]),
        },
        "joint_05": joint,
    }


def q3() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        train = load_window(model, "train")
        cutoffs = _training_cutoffs(train)
        for name, info in cutoffs.items():
            if info is None:
                rows.append({"model": model, "cutoff": name, "window": "train", "threshold": np.nan,
                             "note": "no training cutoff meets both 0.05 targets at the 50% floor"})
                continue
            threshold = info["threshold"]
            for window in WINDOWS:
                df = load_window(model, window)
                y = df["y"].to_numpy()
                p = df["p"].to_numpy()
                a = df["amount"].to_numpy()
                keep = p < threshold
                ee = df["ee"].to_numpy()
                young = df["young"].to_numpy()
                female = df["female"].to_numpy()
                male = df["male"].to_numpy()
                u_exp = loan_utility(p, a)
                u_real = loan_utility(y, a)
                rows.append(
                    {
                        "model": model,
                        "cutoff": name,
                        "threshold": threshold,
                        "train_keep_at_selection": info["train_keep"],
                        "window": window,
                        "n": int(len(df)),
                        "n_kept": int(keep.sum()),
                        "keep_rate": float(keep.mean()),
                        "default_rate_kept": float(y[keep].mean()) if keep.any() else np.nan,
                        "residence_eo": keep_gap(keep, y, ~ee, ee),
                        "young_eo_within_ee": keep_gap(keep, y, young & ee, ~young & ee),
                        "young_eo_pooled": keep_gap(keep, y, young, ~young),
                        "gender_eo_recorded": keep_gap(keep, y, female, male),
                        "expected_profit_per_kept": _per_kept(u_exp, keep),
                        "realised_profit_per_kept": _per_kept(u_real, keep),
                        "mean_amount_kept": _per_kept(a, keep),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "q3_frozen_cutoff.csv", index=False)
    print("\n=== Q3 frozen training cutoffs applied unchanged to later windows ===")
    print(out.round(3).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Q4: Bondora's own rating / PD benchmark and mix-standardised AUC
# ---------------------------------------------------------------------------

RATING_RISK = {"AA": 1, "A": 2, "B": 3, "C": 4, "D": 5, "E": 6, "F": 7, "HR": 8}


def _weighted_auc(y: np.ndarray, score: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(score) & np.isfinite(weights) & (weights >= 0)
    if mask.sum() < 2 or len(np.unique(y[mask])) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y[mask], score[mask], sample_weight=weights[mask]))
    except ValueError:
        return float("nan")


def q4() -> pd.DataFrame:
    af = pd.read_parquet(ANALYSIS / "analysis_frame.parquet")
    af["rating_risk"] = af["Rating"].map(RATING_RISK)
    af["cell"] = af["Country"].astype(str) + "_" + np.where(
        af["NewCreditCustomer"].astype(bool), "new", "returning"
    )
    train_cell_share = af.loc[af["is_train"], "cell"].value_counts(normalize=True)

    rows = []
    for window in WINDOWS:
        part = af[af[f"is_{window}"]].reset_index(drop=True)
        y = part["default_12m"].to_numpy().astype(int)
        cell = part["cell"].astype(str).to_numpy()
        target_share = pd.Series(cell).value_counts(normalize=True)
        weight = np.array([train_cell_share.get(c, 0.0) / target_share.get(c, np.nan) for c in cell], dtype=float)
        weight = np.nan_to_num(weight, nan=0.0)
        ee = (part["Country"].astype(str) == "EE").to_numpy()

        score_cols = {
            "xgboost_frozen": None,
            "logistic_frozen": None,
            "bondora_pd": pd.to_numeric(part["ProbabilityOfDefault"], errors="coerce").to_numpy(),
            "bondora_rating": pd.to_numeric(part["rating_risk"], errors="coerce").to_numpy(),
        }
        for model in MODELS:
            scores = pd.read_parquet(ANALYSIS / "scores" / f"{model}__{window}.parquet")
            if len(scores) != len(part):
                raise RuntimeError(f"Q4 alignment error {model}/{window}: {len(scores)} vs {len(part)}")
            if not np.array_equal(scores["y_true"].to_numpy().astype(int), y):
                raise RuntimeError(f"Q4 label alignment error {model}/{window}")
            score_cols[f"{model}_frozen"] = scores["y_score"].to_numpy(dtype=float)

        for score_name, score in score_cols.items():
            rows.append(
                {
                    "window": window,
                    "score": score_name,
                    "n": int(len(part)),
                    "default_rate": float(y.mean()),
                    "auc": _auc(y, score),
                    "auc_reweighted_train_cc": _weighted_auc(y, score, weight),
                    "auc_within_ee": _auc(y[ee], score[ee]) if ee.sum() else np.nan,
                    "mean_score": float(np.nanmean(score)),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "q4_benchmarks.csv", index=False)
    print("\n=== Q4 own-rating benchmark and mix-standardised AUC ===")
    print(out.round(3).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Q5: paired contrasts for country and within-Estonia age gaps
# ---------------------------------------------------------------------------

def q5() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        frames = {w: load_window(model, w) for w in WINDOWS}

        def stat(df: pd.DataFrame) -> dict:
            y = df["y"].to_numpy()
            p = df["p"].to_numpy()
            a = df["amount"].to_numpy()
            keep = keep_matrix(p)
            k = keep[:, mid_index(keep)]
            ee = df["ee"].to_numpy()
            young = df["young"].to_numpy()
            u = loan_utility(p, a)
            cy = cost_of_fairness(keep, y, u, young, ~young, target=0.05, floor=0.50)
            return {
                "residence_eo_nonee": keep_gap(k, y, ~ee, ee),
                "young_eo_within_ee": keep_gap(k, y, young & ee, ~young & ee),
                "young_eo_pooled": keep_gap(k, y, young, ~young),
                "young_cof_05": cy["cost"],
            }

        points, arrays = cluster_bootstrap(
            frames, stat, n_boot=config.SECONDARY_BOOTSTRAP_N, seed=config.SECONDARY_BOOTSTRAP_SEED
        )
        c = contrasts(points, arrays, (("covid", "train"), ("covid", "oot"), ("oot", "train")), group=model)
        c["excludes_zero"] = ~((c["lo"] <= 0) & (c["hi"] >= 0))
        rows.append(c)

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "q5_country_age_contrasts.csv", index=False)
    print("\n=== Q5 paired contrasts for country and within-Estonia age gaps ===")
    print(out.round(3).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Q6: recalibration-only profit arm and realised profit
# ---------------------------------------------------------------------------

def _fit_recalibrators(oot: pd.DataFrame) -> tuple[LogisticRegression, IsotonicRegression]:
    p = np.clip(oot["p"].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    y = oot["y"].to_numpy().astype(int)
    logit = LogisticRegression(max_iter=1000).fit(z, y)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    return logit, iso


def _apply_logit_recal(logit: LogisticRegression, p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    z = np.log(pc / (1 - pc)).reshape(-1, 1)
    return logit.predict_proba(z)[:, 1]


def q6() -> pd.DataFrame:
    all_summary, all_contrasts, diag_rows = [], [], []
    for model in MODELS:
        covid = load_window(model, "covid").copy()
        oot = load_window(model, "oot")
        logit, iso = _fit_recalibrators(oot)

        p_cols = {
            "frozen": covid["p"].to_numpy(dtype=float),
            "frozen_recal_logit": _apply_logit_recal(logit, covid["p"].to_numpy(dtype=float)),
            "frozen_recal_iso": iso.predict(covid["p"].to_numpy(dtype=float)),
        }
        for policy in ("train_plus_oot", "oot_only"):
            frame = _aligned_frame(model, "covid", policy, covid)
            p_cols[f"retrain_{policy}"] = frame["p"].to_numpy(dtype=float)
        frame = covid.copy()
        for name, values in p_cols.items():
            frame[f"p__{name}"] = values

        diag_rows.append(
            {
                "model": model,
                "window": "oot",
                "observed_default": float(oot["y"].mean()),
                "mean_frozen_score": float(oot["p"].mean()),
                "mean_recal_logit": float(_apply_logit_recal(logit, oot["p"].to_numpy())[ :].mean()),
                "mean_recal_iso": float(iso.predict(oot["p"].to_numpy()).mean()),
            }
        )
        diag_rows.append(
            {
                "model": model,
                "window": "covid",
                "observed_default": float(covid["y"].mean()),
                "mean_frozen_score": float(covid["p"].mean()),
                "mean_recal_logit": float(p_cols["frozen_recal_logit"].mean()),
                "mean_recal_iso": float(p_cols["frozen_recal_iso"].mean()),
            }
        )

        policies = list(p_cols)

        def stat(df: pd.DataFrame) -> dict:
            y = df["y"].to_numpy()
            a = df["amount"].to_numpy()
            female = df["female"].to_numpy()
            male = df["male"].to_numpy()
            u_real = loan_utility(y, a)
            out = {}
            for name in policies:
                p = df[f"p__{name}"].to_numpy(dtype=float)
                keep = keep_matrix(p)
                mid = mid_index(keep)
                k = keep[:, mid]
                u_exp = loan_utility(p, a)
                out[f"{name}__auc"] = _auc(y, p)
                out[f"{name}__keep_rate"] = float(k.mean())
                out[f"{name}__default_rate_kept"] = float(y[k].mean()) if k.any() else np.nan
                out[f"{name}__expected_profit"] = _per_kept(u_exp, k)
                out[f"{name}__realised_profit"] = _per_kept(u_real, k)
                out[f"{name}__gender_eo"] = keep_gap(k, y, female, male)
            return out

        points, arrays = cluster_bootstrap(
            {"covid": frame}, stat, n_boot=config.SECONDARY_BOOTSTRAP_N, seed=config.SECONDARY_BOOTSTRAP_SEED
        )
        s = summarize(points, arrays, group=model).rename(columns={"window": "_window"})
        # split policy and metric
        s["policy"] = s["metric"].str.split("__", n=1).str[0]
        s["metric_name"] = s["metric"].str.split("__", n=1).str[1]
        s["policy"] = s["policy"].str.replace("__", "_", regex=False)
        all_summary.append(s)

        for name in policies:
            if name == "frozen":
                continue
            for metric_name in ("expected_profit", "realised_profit", "auc"):
                key_a = f"{name}__{metric_name}"
                key_b = f"frozen__{metric_name}"
                diff = arrays["covid"][key_a] - arrays["covid"][key_b]
                lo, hi = _ci(diff)
                all_contrasts.append(
                    {
                        "model": model,
                        "policy": name,
                        "metric": metric_name,
                        "point_difference_vs_frozen": float(points["covid"][key_a] - points["covid"][key_b]),
                        "lo": lo,
                        "hi": hi,
                        "excludes_zero": bool(not (lo <= 0 <= hi)) if np.isfinite(lo) and np.isfinite(hi) else False,
                    }
                )

    summary = pd.concat(all_summary, ignore_index=True)
    contrasts_df = pd.DataFrame(all_contrasts)
    diag = pd.DataFrame(diag_rows)
    summary.to_csv(OUT / "q6_profit_policy_summary.csv", index=False)
    contrasts_df.to_csv(OUT / "q6_profit_contrasts.csv", index=False)
    diag.to_csv(OUT / "q6_recalibration_diagnostics.csv", index=False)
    show = summary[summary["metric_name"].isin(
        ["expected_profit", "realised_profit", "auc", "default_rate_kept"]
    )]
    print("\n=== Q6 recalibration arm and realised profit ===")
    print(diag.round(3).to_string(index=False))
    print(show[["group", "policy", "metric_name", "point", "lo", "hi"]].round(3).to_string(index=False))
    print("\nDifferences vs frozen:")
    print(contrasts_df.round(3).to_string(index=False))
    return summary


# ---------------------------------------------------------------------------
# Q7: quota cost scale and contractual-interest margin
# ---------------------------------------------------------------------------

def _quota_keep(p: np.ndarray, country: np.ndarray) -> np.ndarray:
    keep = np.zeros(len(p), bool)
    for c in np.unique(country):
        m = country == c
        keep[m] = p[m] < np.quantile(p[m], 0.5)
    return keep


def q7() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for window in WINDOWS:
            df = load_window(model, window)
            y = df["y"].to_numpy()
            p = df["p"].to_numpy()
            a = df["amount"].to_numpy()
            ee = df["ee"].to_numpy()
            country = df["country"].to_numpy()
            keep = _mid_keep(p)
            quota = _quota_keep(p, country)

            u_norm = loan_utility(p, a)
            u_real = loan_utility(y, a)
            rate = np.nan_to_num(df["interest"].to_numpy() / 100.0, nan=config.UTILITY_MARGIN_RATE)
            u_int = loan_utility(p, a, margin=rate)

            single = _per_kept(u_norm, keep)
            quota_val = _per_kept(u_norm, quota)
            single_real = _per_kept(u_real, keep)
            quota_real = _per_kept(u_real, quota)
            single_int = _per_kept(u_int, keep)
            quota_int = _per_kept(u_int, quota)
            mean_amount = float(a.mean())
            quota_cost = single - quota_val
            quota_real_cost = single_real - quota_real
            quota_int_cost = single_int - quota_int
            rows.append(
                {
                    "model": model,
                    "window": window,
                    "n": int(len(df)),
                    "mean_amount": mean_amount,
                    "single_keep_rate": float(keep.mean()),
                    "quota_keep_rate": float(quota.mean()),
                    "share_ee_kept_single": float(ee[keep].mean()) if keep.any() else np.nan,
                    "share_ee_kept_quota": float(ee[quota].mean()) if quota.any() else np.nan,
                    "default_rate_kept_single": float(y[keep].mean()) if keep.any() else np.nan,
                    "default_rate_kept_quota": float(y[quota].mean()) if quota.any() else np.nan,
                    "single_expected_profit": single,
                    "quota_expected_profit": quota_val,
                    "quota_cost": quota_cost,
                    "quota_cost_pct_mean_amount": 100 * quota_cost / mean_amount,
                    "quota_cost_pct_abs_single_value": 100 * quota_cost / abs(single) if single != 0 else np.nan,
                    "quota_realised_cost": quota_real_cost,
                    "quota_realised_cost_pct_mean_amount": 100 * quota_real_cost / mean_amount,
                    "mean_interest_rate_margin": float(rate.mean()),
                    "single_interest_profit": single_int,
                    "quota_interest_profit": quota_int,
                    "quota_interest_cost": quota_int_cost,
                    "quota_interest_cost_pct_mean_amount": 100 * quota_int_cost / mean_amount,
                    "quota_interest_cost_pct_abs_single": 100 * quota_int_cost / abs(single_int) if single_int != 0 else np.nan,
                    "quota_residence_gap": keep_gap(quota, y, ~ee, ee),
                }
            )
    out = pd.DataFrame(rows)
    # Merge existing bootstrap intervals for quota cost / realised cost.
    try:
        cb = pd.read_csv(ANALYSIS / "country_blind_summary.csv")
        merge_metrics = {
            "with_country_single_value": "single_expected_profit",
            "with_country_quota_cost": "quota_cost",
            "with_country_quota_realised_cost": "quota_realised_cost",
        }
        piv = cb[cb["metric"].isin(merge_metrics)].pivot_table(
            index=["group", "window"], columns="metric", values=["lo", "hi"], aggfunc="first"
        )
        piv.columns = [f"{stat}_{merge_metrics[metric]}" for stat, metric in piv.columns]
        piv = piv.reset_index().rename(columns={"group": "model"})
        out = out.merge(piv, on=["model", "window"], how="left")
    except Exception as exc:  # pragma: no cover
        print(f"Note: could not merge bootstrap intervals for Q7: {exc}")
    out.to_csv(OUT / "q7_quota_cost.csv", index=False)
    print("\n=== Q7 quota cost scale and contractual-interest margin ===")
    cols = [
        "model", "window", "mean_amount", "quota_cost", "quota_cost_pct_mean_amount",
        "quota_cost_pct_abs_single_value", "quota_realised_cost",
        "quota_realised_cost_pct_mean_amount", "quota_interest_cost",
        "quota_interest_cost_pct_mean_amount", "default_rate_kept_single",
        "default_rate_kept_quota", "quota_residence_gap",
    ]
    print(out[cols].round(2).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Q8: keep-rate curve and calibration by country / age
# ---------------------------------------------------------------------------

def q8() -> pd.DataFrame:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = np.arange(0.30, 0.901, 0.05)
    curve_rows = []
    for model in MODELS:
        for window in WINDOWS:
            df = load_window(model, window)
            y = df["y"].to_numpy()
            p = df["p"].to_numpy()
            a = df["amount"].to_numpy()
            ee = df["ee"].to_numpy()
            young = df["young"].to_numpy()
            female = df["female"].to_numpy()
            male = df["male"].to_numpy()
            order = np.argsort(p, kind="mergesort")
            n = len(df)
            for target in targets:
                k_n = int(round(target * n))
                keep = np.zeros(n, bool)
                keep[order[:k_n]] = True
                u_exp = loan_utility(p, a)
                u_real = loan_utility(y, a)
                curve_rows.append(
                    {
                        "model": model,
                        "window": window,
                        "target_keep_rate": float(target),
                        "keep_rate": float(keep.mean()),
                        "residence_eo": keep_gap(keep, y, ~ee, ee),
                        "estonian_share_kept": float(ee[keep].mean()) if keep.any() else np.nan,
                        "estonian_share_repayers_kept": float(ee[keep & (y == 0)].mean()) if (keep & (y == 0)).any() else np.nan,
                        "young_eo_within_ee": keep_gap(keep, y, young & ee, ~young & ee),
                        "young_eo_pooled": keep_gap(keep, y, young, ~young),
                        "gender_eo_recorded": keep_gap(keep, y, female, male),
                        "expected_profit_per_kept": _per_kept(u_exp, keep),
                        "realised_profit_per_kept": _per_kept(u_real, keep),
                    }
                )
    curve = pd.DataFrame(curve_rows)
    curve.to_csv(OUT / "q8_keep_rate_curve.csv", index=False)

    # Figure for xgboost (primary): residence gap and Estonian share against keep rate.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for window in WINDOWS:
        sub = curve[(curve["model"] == "xgboost") & (curve["window"] == window)]
        axes[0].plot(sub["keep_rate"], sub["residence_eo"], marker="o", label=window)
        axes[1].plot(sub["keep_rate"], sub["estonian_share_kept"], marker="o", label=window)
    axes[0].set_xlabel("Keep rate")
    axes[0].set_ylabel("Residence gap (non-EE minus EE, repayers)")
    axes[0].set_title("Residence gap vs keep rate")
    axes[0].axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Keep rate")
    axes[1].set_ylabel("Estonian share of kept loans")
    axes[1].set_title("Estonian share of kept loans vs keep rate")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.suptitle("Gradient boosting, frozen scores")
    fig.tight_layout()
    fig.savefig(OUT / "q8_keep_rate_curve_xgboost.png", dpi=150)
    plt.close(fig)

    # Calibration by country and under-25.
    cal_rows = []
    for model in MODELS:
        for window in WINDOWS:
            df = load_window(model, window)
            y = df["y"].to_numpy()
            p = df["p"].to_numpy()
            ee = df["ee"].to_numpy()
            young = df["young"].to_numpy()
            country = df["country"].to_numpy()
            groups = [
                ("overall", "all", np.ones(len(df), bool)),
                *[("country", c, country == c) for c in config.COUNTRIES],
                ("age", "under_25", young),
                ("age", "25_plus", ~young),
            ]
            for group_type, group, mask in groups:
                if not mask.any():
                    continue
                cal_rows.append(
                    {
                        "model": model,
                        "window": window,
                        "group_type": group_type,
                        "group": group,
                        "n": int(mask.sum()),
                        "default_rate": float(y[mask].mean()),
                        "mean_predicted_pd": float(p[mask].mean()),
                        "calibration_gap": float(p[mask].mean() - y[mask].mean()),
                    }
                )
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(OUT / "q8_calibration_groups.csv", index=False)
    print("\n=== Q8 calibration by country and age ===")
    show = cal[cal["model"] == "xgboost"]
    print(show.round(3).to_string(index=False))
    print("\nKeep-rate curve endpoints (xgboost):")
    sub = curve[(curve["model"] == "xgboost") & (curve["target_keep_rate"].isin([0.30, 0.50, 0.70, 0.90]))]
    print(sub[["window", "target_keep_rate", "residence_eo", "estonian_share_kept", "young_eo_within_ee"]].round(3).to_string(index=False))
    return curve


# ---------------------------------------------------------------------------
# Q9: retraining lag (six-month labels observable by 1 March 2020)
# ---------------------------------------------------------------------------

def _six_month_label(df: pd.DataFrame, decision_date: str = "2020-03-01", horizon: int = 180) -> np.ndarray:
    loan = parse_dates(df["LoanDate"])
    default = parse_dates(df["DefaultDate"])
    decision = pd.Timestamp(decision_date)
    eligible = (decision - loan).dt.days >= horizon
    ttd = (default - loan).dt.days
    return (eligible & default.notna() & (ttd >= 0) & (ttd <= horizon)).astype(int)


def q9() -> pd.DataFrame:
    af = pd.read_parquet(ANALYSIS / "analysis_frame.parquet")
    af["default_6m_decision"] = _six_month_label(af, decision_date="2020-03-01")
    af["default_6m_eval"] = _six_month_label(af, decision_date=config.REPORT_AS_OF)
    loan_date = parse_dates(af["LoanDate"])
    is_train = af["is_train"].to_numpy()
    is_covid = af["is_covid"].to_numpy()
    recent = (
        (loan_date >= pd.Timestamp(config.OOT_START)).to_numpy()
        & (loan_date < pd.Timestamp("2019-09-01")).to_numpy()
    )
    feature_cols = model_feature_columns()
    covid = af[is_covid].reset_index(drop=True)
    y12 = covid["default_12m"].to_numpy()
    y6 = covid["default_6m_eval"].to_numpy()

    rows = []
    score_store: dict[str, dict[str, np.ndarray]] = {}

    for model_name in MODELS:
        # Existing 12-month policies.
        for policy in POLICIES:
            if policy == "frozen":
                frame = load_window(model_name, "covid")
                p = frame["p"].to_numpy()
            else:
                frame = load_policy_window(model_name, "covid", policy)
                # align to analysis-frame COVID labels
                p = frame["p"].to_numpy()
            if len(p) != len(covid):
                raise RuntimeError(f"Q9 baseline alignment error {model_name}/{policy}")
            score_store.setdefault(model_name, {})[policy] = p

        # 6-month-label refits.
        train_df = af[is_train].copy()
        lag_df = af[is_train | recent].copy()
        specs = [
            ("train_only_6m", train_df, train_df["default_6m_decision"].to_numpy(), "6m"),
            ("lagged_6m", lag_df, lag_df["default_6m_decision"].to_numpy(), "6m"),
            (
                "mixed_lagged",
                lag_df,
                np.where(lag_df["is_train"].to_numpy(), lag_df["default_12m"].to_numpy(), lag_df["default_6m_decision"].to_numpy()),
                "12m_train+6m_recent",
            ),
        ]
        for policy, train_part, y_train, label_desc in specs:
            print(f"Fitting {model_name}/{policy}: n={len(train_part):,}, labels={label_desc}", flush=True)
            model = get_model(model_name)
            model.fit(
                coerce_feature_frame(train_part, feature_cols),
                np.asarray(y_train, dtype=int),
            )
            p = model.predict_proba(coerce_feature_frame(covid, feature_cols))
            score_store[model_name][policy] = np.asarray(p, dtype=float)
            rows.append(
                {
                    "model": model_name,
                    "policy": policy,
                    "label_horizon": label_desc,
                    "n_train": int(len(train_part)),
                    "train_start": str(pd.to_datetime(train_part["LoanDate"]).min().date()),
                    "train_end": str(pd.to_datetime(train_part["LoanDate"]).max().date()),
                    "refit": True,
                }
            )
        # Add metadata rows for existing policies (compute metrics below in one pass).
        for policy in POLICIES:
            rows.append(
                {
                    "model": model_name,
                    "policy": policy,
                    "label_horizon": "12m",
                    "n_train": int(af["is_train"].sum()) if policy == "frozen" else int((af["is_train"] | af["is_oot"]).sum() if policy == "train_plus_oot" else af["is_oot"].sum()),
                    "train_start": str(pd.to_datetime(af.loc[af["is_train"], "LoanDate"]).min().date()) if policy == "frozen" else (str(pd.to_datetime(af.loc[af["is_train"] | af["is_oot"], "LoanDate"]).min().date()) if policy == "train_plus_oot" else str(pd.to_datetime(af.loc[af["is_oot"], "LoanDate"]).min().date())),
                    "train_end": str(pd.to_datetime(af.loc[af["is_train"], "LoanDate"]).max().date()) if policy == "frozen" else (str(pd.to_datetime(af.loc[af["is_train"] | af["is_oot"], "LoanDate"]).max().date()) if policy == "train_plus_oot" else str(pd.to_datetime(af.loc[af["is_oot"], "LoanDate"]).max().date())),
                    "refit": False,
                }
            )

    # Evaluate every policy on the same COVID frame.
    eval_frame = covid.copy()
    ee = (eval_frame["Country"].astype(str) == "EE").to_numpy()
    young = (pd.to_numeric(eval_frame["Age"], errors="coerce") < 25).to_numpy()
    female = (pd.to_numeric(eval_frame["Gender"], errors="coerce") == config.GENDER_FEMALE).to_numpy()
    male = (pd.to_numeric(eval_frame["Gender"], errors="coerce") == config.GENDER_MALE).to_numpy()
    amount = pd.to_numeric(eval_frame["Amount"], errors="coerce").fillna(0).to_numpy()

    out_rows = []
    for meta in rows:
        model_name, policy = meta["model"], meta["policy"]
        p = score_store[model_name][policy]
        keep = _mid_keep(p)
        u_exp = loan_utility(p, amount)
        u_real = loan_utility(y12, amount)
        cy = cost_of_fairness(keep_matrix(p), y12, u_exp, young, ~young, target=0.05, floor=0.50)
        out_rows.append(
            {
                **meta,
                "auc_12m": _auc(y12, p),
                "auc_6m": _auc(y6, p),
                "keep_rate": float(keep.mean()),
                "mid_gender_eo": keep_gap(keep, y12, female, male),
                "residence_eo": keep_gap(keep, y12, ~ee, ee),
                "young_eo_within_ee": keep_gap(keep, y12, young & ee, ~young & ee),
                "young_cof_05": cy["cost"],
                "expected_profit_per_kept": _per_kept(u_exp, keep),
                "realised_profit_per_kept": _per_kept(u_real, keep),
                "default_rate_kept_12m": float(y12[keep].mean()) if keep.any() else np.nan,
            }
        )
    out = pd.DataFrame(out_rows)
    out.to_csv(OUT / "q9_retrain_lag.csv", index=False)

    # Paired borrower-bootstrap contrasts of AUC_12m on COVID.
    af_covid_users = eval_frame["UserName"].astype(str).to_numpy()
    boot_rows = []
    for model_name in MODELS:
        policies = list(score_store[model_name])
        for target_label, y_target in (("12m", y12), ("6m", y6)):
            boot_frame = pd.DataFrame({"y": y_target, "username": af_covid_users})
            for pol in policies:
                boot_frame[f"p__{pol}"] = score_store[model_name][pol]
            points, arrays = paired_auc_bootstrap(
                boot_frame, [f"p__{pol}" for pol in policies], n_boot=config.SECONDARY_BOOTSTRAP_N, seed=config.SECONDARY_BOOTSTRAP_SEED
            )
            comparisons = [
                ("lagged_6m", "frozen"),
                ("lagged_6m", "train_plus_oot"),
                ("mixed_lagged", "frozen"),
                ("lagged_6m", "mixed_lagged"),
            ]
            for a, b in comparisons:
                ka, kb = f"p__{a}", f"p__{b}"
                if ka not in points or kb not in points:
                    continue
                diff = arrays[ka] - arrays[kb]
                lo, hi = _ci(diff)
                boot_rows.append(
                    {
                        "model": model_name,
                        "target_label": target_label,
                        "left": a,
                        "right": b,
                        "contrast": f"{a}_minus_{b}",
                        "auc_left": points[ka],
                        "auc_right": points[kb],
                        "auc_difference": points[ka] - points[kb],
                        "lo": lo,
                        "hi": hi,
                        "excludes_zero": bool(not (lo <= 0 <= hi)) if np.isfinite(lo) and np.isfinite(hi) else False,
                    }
                )
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT / "q9_auc_contrasts.csv", index=False)
    print("\n=== Q9 retraining lag as of 1 March 2020 ===")
    show_cols = [
        "model", "policy", "label_horizon", "n_train", "auc_12m", "auc_6m",
        "mid_gender_eo", "residence_eo", "young_eo_within_ee", "young_cof_05",
        "expected_profit_per_kept", "realised_profit_per_kept",
    ]
    print(out[show_cols].round(3).to_string(index=False))
    print("\nAUC pairwise contrasts:")
    print(boot_df.round(3).to_string(index=False))
    return out


# ---------------------------------------------------------------------------
# Q10: clean-period gender gap on Estonia + Finland only
# ---------------------------------------------------------------------------

def q10() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        oot = load_window(model, "oot")
        periods = {
            "oot_clean": oot[oot["clean"]].reset_index(drop=True),
            "covid": load_window(model, "covid"),
        }
        for name, df in periods.items():
            y = df["y"].to_numpy()
            p = df["p"].to_numpy()
            keep = _mid_keep(p)
            female, male = df["female"].to_numpy(), df["male"].to_numpy()
            ee, fi = df["ee"].to_numpy(), (df["country"] == "FI").to_numpy()
            cc = df["country_customer"].to_numpy()
            ee_fi = ee | fi
            rows.append(
                {
                    "model": model,
                    "period": name,
                    "n": int(len(df)),
                    "n_recorded_gender": int((female | male).sum()),
                    "share_female_recorded": float(female[female | male].mean()) if (female | male).any() else np.nan,
                    "n_recorded_ee_fi": int(((female | male) & ee_fi).sum()),
                    "share_female_recorded_ee_fi": float(female[(female | male) & ee_fi].mean())
                    if ((female | male) & ee_fi).any() else np.nan,
                    "eo_signed": keep_gap(keep, y, female, male),
                    "eo_within_ee": keep_gap(keep, y, female & ee, male & ee),
                    "eo_ee_fi": keep_gap(keep, y, female & ee_fi, male & ee_fi),
                    "eo_std_cc": standardised_gap(keep, y, female, male, cc),
                    "eo_std_cc_ee_fi": standardised_gap(keep, y, female & ee_fi, male & ee_fi, cc),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "q10_gender_clean_spain.csv", index=False)
    print("\n=== Q10 clean-period gender gap, Estonia + Finland only ===")
    print(out.round(3).to_string(index=False))
    return out


FUNCS = {
    "q1": q1,
    "q2": q2,
    "q3": q3,
    "q4": q4,
    "q5": q5,
    "q6": q6,
    "q7": q7,
    "q8": q8,
    "q9": q9,
    "q10": q10,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="all", help="comma-separated list, e.g. q1,q5")
    args = parser.parse_args()
    selected = list(FUNCS) if args.only == "all" else [x.strip().lower() for x in args.only.split(",")]
    for key in selected:
        if key not in FUNCS:
            raise SystemExit(f"Unknown question {key}. Choose from {list(FUNCS)}")
        FUNCS[key]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
