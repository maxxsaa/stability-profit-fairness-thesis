#!/usr/bin/env python3
"""Why Estonia is kept, what a country-fair cutoff costs, and how many loans each borrower has.

Four questions behind the country-of-residence results:
  1. Profile: do Finnish and Spanish borrowers differ from Estonian ones on the
     other inputs, and does the default gap survive inside customer type and
     income verification?
  2. Country-blind refit: refit both models without the Country input. If the
     Estonian share of kept loans stays high, the filter runs through the other
     inputs; if it falls, the Country input carries it.
  3. Country-fair cutoff: cost of fairness for the residence gap (non-Estonia
     minus Estonia, repayers kept), same objective and floor as gender and age,
     plus a country-quota policy where each country keeps its own half.
  4. Loans per borrower: how often one borrower holds several loans per window.

Writes:
  - country_profile.csv              window × country feature and default profile
  - country_default_strata.csv       default rate by country × customer type / verification
  - country_blind_summary.csv        point + 95% cluster-bootstrap interval, per model
  - country_blind_contrasts.csv      paired COVID − training / out-of-time differences
  - loans_per_borrower.csv           window × number of loans held
Copies the first four into thesis_tables/ as table20*.csv and the last as table21.
Saves scores as {model}_nocountry__{window}.parquet, models tagged train_only_nocountry.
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
RESIDENCE_TARGETS = (0.05, 0.10, 0.20)
PAIRS = (("covid", "train"), ("covid", "oot"), ("oot", "train"))
VERIFIED_INCOME_AND_EXPENSES = 4.0


def _windows(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {w: frame[frame[f"is_{w}"]] for w in WINDOWS}


def profile(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, strata = [], []
    for window, part in _windows(frame).items():
        for country in (*config.COUNTRIES, "all"):
            sub = part if country == "all" else part[part[config.COUNTRY_COL] == country]
            income = sub["IncomeTotal"].astype(float)
            liab = sub["LiabilitiesTotal"].astype(float)
            ratio = (liab / income.where(income > 0)).replace([np.inf, -np.inf], np.nan)
            new = sub["NewCreditCustomer"].astype(bool)
            rows.append(
                {
                    "window": window,
                    "country": country,
                    "n": int(len(sub)),
                    "default_rate": float(sub["default_12m"].mean()),
                    "default_new": float(sub.loc[new, "default_12m"].mean()),
                    "default_returning": float(sub.loc[~new, "default_12m"].mean()),
                    "share_returning": float((~new).mean()),
                    "share_verified": float((sub["VerificationType"] == VERIFIED_INCOME_AND_EXPENSES).mean()),
                    "median_income": float(income.median()),
                    "median_liabilities": float(liab.median()),
                    "median_liab_to_income": float(ratio.median()),
                    "median_amount": float(sub["Amount"].astype(float).median()),
                    "median_duration": float(sub["LoanDuration"].astype(float).median()),
                    "mean_previous_loans": float(sub["NoOfPreviousLoansBeforeLoan"].astype(float).mean()),
                    "median_age": float(sub[config.AGE_COL].astype(float).median()),
                }
            )
        for country in config.COUNTRIES:
            sub = part[part[config.COUNTRY_COL] == country]
            for name, key in (
                ("customer", np.where(sub["NewCreditCustomer"].astype(bool), "new", "returning")),
                (
                    "verification",
                    np.where(sub["VerificationType"] == VERIFIED_INCOME_AND_EXPENSES, "verified", "not_verified"),
                ),
            ):
                g = sub.groupby(key)["default_12m"].agg(["mean", "size"])
                for level, r in g.iterrows():
                    strata.append(
                        {
                            "window": window,
                            "country": country,
                            "stratum": name,
                            "level": level,
                            "n": int(r["size"]),
                            "default_rate": float(r["mean"]),
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(strata)


def refit_without_country(frame: pd.DataFrame, model_name: str) -> None:
    cols = [c for c in model_feature_columns() if c != config.COUNTRY_COL]
    attr = get_attribute()
    train = frame[frame["is_train"]]
    model = get_model(model_name)
    model.fit(coerce_feature_frame(train, cols), train["default_12m"].to_numpy())
    save_model(model, model_name, tag="train_only_nocountry")
    for window in WINDOWS:
        part = frame[frame[f"is_{window}"]]
        save_scores(
            model=f"{model_name}_nocountry",
            window=window,
            y_true=part["default_12m"].to_numpy(),
            y_score=model.predict_proba(coerce_feature_frame(part, cols)),
            sensitive=attr.encoded(part),
            amount=part["Amount"].fillna(0).to_numpy(),
            extra=borrower_columns(part, id_prefix=window),
        )


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


def _quota_keep(p: np.ndarray, country: np.ndarray) -> np.ndarray:
    """Each country keeps the lower-scored half of its own loans."""
    keep = np.zeros(len(p), bool)
    for c in np.unique(country):
        m = country == c
        keep[m] = p[m] < np.quantile(p[m], 0.5)
    return keep


def _per_kept(u: np.ndarray, k: np.ndarray) -> float:
    return float(u[k].mean()) if k.any() else float("nan")


def _one(df: pd.DataFrame, col: str, prefix: str) -> dict:
    y = df["y"].to_numpy()
    p = df[col].to_numpy()
    a = df["amount"].to_numpy()
    ee = df["ee"].to_numpy()
    country = df["country"].to_numpy()
    female, male, young = df["female"].to_numpy(), df["male"].to_numpy(), df["young"].to_numpy()
    keep = keep_matrix(p)
    k = keep[:, mid_index(keep)]
    u = loan_utility(p, a)
    out = {
        f"{prefix}auc": _auc(y, p),
        f"{prefix}auc_ee": _auc(y[ee], p[ee]),
        f"{prefix}share_ee_kept": float(ee[k].mean()) if k.any() else float("nan"),
        f"{prefix}residence_eo": keep_gap(k, y, ~ee, ee),
        f"{prefix}gender_eo": keep_gap(k, y, female, male),
        f"{prefix}young_eo": keep_gap(k, y, young, ~young),
        f"{prefix}mean_p_nonee_minus_ee": float(p[~ee].mean() - p[ee].mean()),
    }
    for target in RESIDENCE_TARGETS:
        c = cost_of_fairness(keep, y, u, ~ee, ee, target=target, floor=0.50)
        tag = f"{target:.2f}".replace("0.", "")
        out[f"{prefix}cof_res_{tag}"] = c["cost"]
        out[f"{prefix}cof_res_{tag}_fair_keep"] = c["fair_keep"]
    single = _per_kept(u, k)
    q = _quota_keep(p, country)
    realised = loan_utility(y, a)
    out.update(
        {
            f"{prefix}single_value": single,
            f"{prefix}single_default_kept": float(y[k].mean()),
            f"{prefix}single_realised_value": _per_kept(realised, k),
            f"{prefix}quota_value": _per_kept(u, q),
            f"{prefix}quota_cost": single - _per_kept(u, q),
            f"{prefix}quota_realised_cost": _per_kept(realised, k) - _per_kept(realised, q),
            f"{prefix}quota_default_kept": float(y[q].mean()),
            f"{prefix}quota_residence_eo": keep_gap(q, y, ~ee, ee),
            f"{prefix}quota_gender_eo": keep_gap(q, y, female, male),
            f"{prefix}quota_young_eo": keep_gap(q, y, young, ~young),
        }
    )
    return out


def stats(df: pd.DataFrame) -> dict:
    w = _one(df, "p", "with_country_")
    b = _one(df, "p_nocountry", "no_country_")
    out = {**w, **b}
    out["diff_share_ee_kept"] = b["no_country_share_ee_kept"] - w["with_country_share_ee_kept"]
    out["diff_residence_eo"] = b["no_country_residence_eo"] - w["with_country_residence_eo"]
    out["diff_auc"] = b["no_country_auc"] - w["with_country_auc"]
    return out


def loans_per_borrower(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    parts = {**_windows(frame), "all": frame[frame[[f"is_{w}" for w in WINDOWS]].any(axis=1)]}
    for window, part in parts.items():
        counts = part.groupby(config.USERNAME_COL).size()
        bins = counts.clip(upper=5)
        n_borrowers = len(counts)
        for k in range(1, 6):
            hit = bins == k
            rows.append(
                {
                    "window": window,
                    "loans": "5+" if k == 5 else str(k),
                    "n_borrowers": int(hit.sum()),
                    "share_borrowers": float(hit.sum() / n_borrowers),
                    "share_loans": float(counts[hit].sum() / counts.sum()),
                    "mean_loans_per_borrower": float(counts.mean()),
                    "max_loans": int(counts.max()),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    analysis = config.ANALYSIS_DIR
    thesis = analysis / "thesis_tables"
    thesis.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(analysis / "analysis_frame.parquet")

    prof, strata = profile(frame)
    prof.to_csv(analysis / "country_profile.csv", index=False)
    prof.to_csv(thesis / "table20_country_profile.csv", index=False)
    strata.to_csv(analysis / "country_default_strata.csv", index=False)
    strata.to_csv(thesis / "table20b_country_default_strata.csv", index=False)
    print(prof.round(3).to_string(index=False))
    print(strata.round(3).to_string(index=False))

    lpb = loans_per_borrower(frame)
    lpb.to_csv(analysis / "loans_per_borrower.csv", index=False)
    lpb.to_csv(thesis / "table21_loans_per_borrower.csv", index=False)
    print(lpb.round(3).to_string(index=False))

    summaries, contrast_rows = [], []
    for model in MODELS:
        print(f"=== refit {model} without Country ===", flush=True)
        refit_without_country(frame, model)
        frames = {}
        for window in WINDOWS:
            base = load_window(model, window)
            blind = load_window(f"{model}_nocountry", window)
            if not np.array_equal(base["y"].to_numpy(), blind["y"].to_numpy()):
                raise RuntimeError(f"{model}/{window}: rows do not align")
            base["p_nocountry"] = blind["p"].to_numpy()
            frames[window] = base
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
    summary.to_csv(analysis / "country_blind_summary.csv", index=False)
    contrast_df.to_csv(analysis / "country_blind_contrasts.csv", index=False)
    summary.to_csv(thesis / "table20c_country_blind.csv", index=False)
    contrast_df.to_csv(thesis / "table20d_country_blind_contrasts.csv", index=False)
    print(summary[summary["group"] == "xgboost"].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
