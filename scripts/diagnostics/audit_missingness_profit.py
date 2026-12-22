#!/usr/bin/env python3
"""Missingness / schema audit for Bondora predictor + profit freeze."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.labels import add_default_12m  # noqa: E402
from src.raw_io import parse_dates, read_raw_csv  # noqa: E402

OUT = config.ANALYSIS_DIR / "diagnostics"

# Candidate predictor families (at-origination intent)
CANDIDATE_PREDICTORS = [
    "Age",
    "Gender",
    "Country",
    "LanguageCode",
    "Education",
    "MaritalStatus",
    "NrOfDependants",
    "EmploymentStatus",
    "EmploymentDurationCurrentEmployer",
    "EmploymentPosition",
    "WorkExperience",
    "OccupationArea",
    "HomeOwnershipType",
    "IncomeTotal",
    "IncomeFromPrincipalEmployer",
    "IncomeFromPension",
    "IncomeFromFamilyAllowance",
    "IncomeFromSocialWelfare",
    "IncomeFromLeavePay",
    "IncomeFromChildSupport",
    "IncomeOther",
    "LiabilitiesTotal",
    "DebtToIncome",
    "FreeCash",
    "MonthlyPayment",
    "MonthlyPaymentDay",
    "Amount",
    "AppliedAmount",
    "LoanDuration",
    "UseOfLoan",
    "NewCreditCustomer",
    "VerificationType",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
    "PreviousEarlyRepaymentsBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
]

# Cash / profit-related fields (evaluation only)
PROFIT_FIELDS = [
    "Interest",
    "InterestAndPenaltyBalance",
    "InterestAndPenaltyPaymentsMade",
    "InterestAndPenaltyWriteOffs",
    "PrincipalBalance",
    "PrincipalPaymentsMade",
    "PrincipalWriteOffs",
    "PrincipalRecovery",
    "AmountOfPreviousInterestAndPenalties",
    "ExpectedLoss",
    "ExpectedReturn",
    "ProbabilityOfDefault",
    "LossGivenDefault",
    "MonthlyPayment",
    "Amount",
    "LoanDuration",
    "DefaultDate",
    "Status",
    "StageActiveSince",
    "Restructured",
    "RecoveryStage",
    "EAD1",
    "EAD2",
]

SENTINEL_NEG1_HINT = {
    "Education",
    "MaritalStatus",
    "EmploymentStatus",
    "HomeOwnershipType",
    "OccupationArea",
    "UseOfLoan",
    "VerificationType",
    "Gender",
    "LanguageCode",
}


def missingness_profile(s: pd.Series) -> dict:
    n = len(s)
    na = int(s.isna().sum())
    out = {
        "dtype": str(s.dtype),
        "n": n,
        "na": na,
        "na_pct": round(100 * na / n, 2) if n else None,
        "nunique": int(s.nunique(dropna=True)),
    }
    if pd.api.types.is_numeric_dtype(s):
        neg1 = int((s == -1).sum())
        zero = int((s == 0).sum())
        out["neg1"] = neg1
        out["neg1_pct"] = round(100 * neg1 / n, 2)
        out["zero"] = zero
        out["zero_pct"] = round(100 * zero / n, 2)
        # "effective missing" for known sentinel fields
        out["eff_missing_pct"] = round(100 * (na + neg1) / n, 2)
    else:
        empty = int((s.astype(str).str.strip() == "").sum()) if s.dtype == object else 0
        out["empty_str"] = empty
        out["empty_str_pct"] = round(100 * empty / n, 2)
        out["eff_missing_pct"] = round(100 * (na + empty) / n, 2)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Loading {config.RAW_LOAN_CSV} ...")
    df = read_raw_csv(config.RAW_LOAN_CSV, low_memory=False)
    df["LoanDate"] = parse_dates(df["LoanDate"])
    print(f"Rows: {len(df):,} | Cols: {df.shape[1]}")

    post = df[df["LoanDate"] >= config.GDPR_CUTOFF].copy()
    pre = df[df["LoanDate"] < config.GDPR_CUTOFF].copy()
    print(f"Pre-{config.GDPR_CUTOFF}: {len(pre):,} | Post: {len(post):,}")

    # --- Full column missingness post-GDPR ---
    rows = []
    for col in df.columns:
        prof = missingness_profile(post[col]) if col in post.columns else {}
        pre_prof = missingness_profile(pre[col]) if col in pre.columns and len(pre) else {}
        rows.append(
            {
                "column": col,
                "post_na_pct": prof.get("na_pct"),
                "post_neg1_pct": prof.get("neg1_pct"),
                "post_zero_pct": prof.get("zero_pct"),
                "post_eff_missing_pct": prof.get("eff_missing_pct"),
                "post_nunique": prof.get("nunique"),
                "post_dtype": prof.get("dtype"),
                "pre_eff_missing_pct": pre_prof.get("eff_missing_pct"),
                "pre_nunique": pre_prof.get("nunique"),
            }
        )
    miss = pd.DataFrame(rows).sort_values("post_eff_missing_pct", ascending=False)
    miss_path = OUT / "missingness_by_column_post2017.csv"
    miss.to_csv(miss_path, index=False)
    print(f"Wrote {miss_path}")

    # --- Candidate predictors focus ---
    present = [c for c in CANDIDATE_PREDICTORS if c in df.columns]
    missing_from_file = [c for c in CANDIDATE_PREDICTORS if c not in df.columns]
    print("\n=== CANDIDATE PREDICTORS (post-2017) ===")
    print(f"In file: {len(present)} | Not in file: {missing_from_file}")

    pred_rows = []
    for col in present:
        p = missingness_profile(post[col])
        verdict = "KEEP_CANDIDATE"
        if p["eff_missing_pct"] is not None and p["eff_missing_pct"] > 40:
            verdict = "DROP_HIGH_MISSING"
        elif p.get("zero_pct", 0) is not None and p.get("zero_pct", 0) > 95 and col in {
            "DebtToIncome",
            "FreeCash",
        }:
            verdict = "DROP_SENTINEL_ZERO"
        elif p.get("nunique", 0) <= 1:
            verdict = "DROP_CONSTANT"
        # Gender special: codes
        if col == "Gender":
            vc = post["Gender"].value_counts(dropna=False).to_dict()
            p["value_counts"] = {str(k): int(v) for k, v in vc.items()}
        pred_rows.append({"column": col, **p, "verdict": verdict})

    pred = pd.DataFrame(pred_rows).sort_values(["verdict", "eff_missing_pct"])
    pred_path = OUT / "predictor_candidates_audit.csv"
    pred.to_csv(pred_path, index=False)
    print(pred[["column", "eff_missing_pct", "neg1_pct", "zero_pct", "nunique", "verdict"]].to_string(index=False))
    print(f"Wrote {pred_path}")

    # --- Profit fields ---
    print("\n=== PROFIT / CASH FIELDS (post-2017) ===")
    profit_present = [c for c in PROFIT_FIELDS if c in df.columns]
    profit_absent = [c for c in PROFIT_FIELDS if c not in df.columns]
    print(f"Absent: {profit_absent}")
    profit_rows = []
    for col in profit_present:
        p = missingness_profile(post[col])
        # also for 12m-eligible COVID-ish subset later — overall post first
        profit_rows.append({"column": col, **p})
        print(
            f"{col:40s} na={p['na_pct']:6.2f}%  "
            f"zero={p.get('zero_pct', float('nan')):6.2f}%  "
            f"nunique={p['nunique']}"
        )
    pd.DataFrame(profit_rows).to_csv(OUT / "profit_fields_audit.csv", index=False)

    # Quick correlations: PrincipalPaymentsMade / InterestAndPenaltyPaymentsMade vs Amount
    for col in [
        "PrincipalPaymentsMade",
        "InterestAndPenaltyPaymentsMade",
        "PrincipalWriteOffs",
        "PrincipalRecovery",
        "PrincipalBalance",
        "InterestAndPenaltyBalance",
    ]:
        if col in post.columns:
            s = pd.to_numeric(post[col], errors="coerce")
            print(
                f"  {col}: median={s.median():.2f}  p90={s.quantile(0.9):.2f}  "
                f"max={s.max():.2f}  nonnull={s.notna().sum():,}"
            )

    # Status distribution post
    if "Status" in post.columns:
        print("\nStatus (post-2017):")
        print(post["Status"].value_counts(dropna=False).head(15).to_string())

    # 12-month default rate on the post-cutoff book
    if "DefaultDate" in post.columns:
        post = add_default_12m(post)
        elig = post[post["eligible_12m"]].copy()
        print(
            f"\nPost-2017 12m-eligible: {len(elig):,} | "
            f"default_12m rate: {elig['default_12m'].mean():.3f}"
        )

    summary = {
        "n_total": int(len(df)),
        "n_post": int(len(post)),
        "n_pre": int(len(pre)),
        "predictor_keep": pred.loc[pred["verdict"] == "KEEP_CANDIDATE", "column"].tolist(),
        "predictor_drop": pred.loc[pred["verdict"] != "KEEP_CANDIDATE", "column"].tolist(),
        "profit_fields_present": profit_present,
        "profit_fields_absent": profit_absent,
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nKEEP candidates ({len(summary['predictor_keep'])}): {summary['predictor_keep']}")
    print(f"DROP ({len(summary['predictor_drop'])}): {summary['predictor_drop']}")
    print("AUDIT DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
