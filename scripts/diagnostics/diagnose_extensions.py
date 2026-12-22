#!/usr/bin/env python3
"""Lab checks that could change the gender, age, or country reading.

Exploratory checks; writes tables under outputs/analysis/diagnostics/.

1. Same UserName across recording regimes (identifier only, not a gender guess).
2. What else jumps at 8 August 2017 and 4 July 2019.
3. Whether sparse-period recorded men look like a mixture on default, age, income.
4. A clean-period proxy for recorded gender, applied to sparse-period recorded men.
   This estimates a hidden share. It does not impute a new fairness gap.
5. Within-Estonia under-25 keep gap by employment, income, and new/returning.
6. Logistic probe: which input group rebuilds the country filter once country is removed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import gender_regime  # noqa: E402
from src.evaluation.age_bands import assign_age_band  # noqa: E402
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.labels import add_default_12m  # noqa: E402
from src.models import get_model  # noqa: E402
from src.raw_io import parse_dates, read_raw_csv  # noqa: E402

OUT = config.ANALYSIS_DIR / "diagnostics"
RAW_COLS = [
    "UserName",
    "Gender",
    "LoanDate",
    "Country",
    "Age",
    "IncomeTotal",
    "NewCreditCustomer",
    "Amount",
    "DefaultDate",
    "NrOfDependants",
    "Education",
    "HomeOwnershipType",
    "EmploymentDurationCurrentEmployer",
    "LiabilitiesTotal",
    "LoanDuration",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
]
HISTORY = [
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
]
AMOUNT = ["Amount", "LoanDuration"]
PROXY_NUM = ["Age", "IncomeTotal", "LiabilitiesTotal"]
PROXY_CAT = ["Education", "HomeOwnershipType", "EmploymentDurationCurrentEmployer"]
PAIRS = (("pre_break", "sparse"), ("sparse", "clean"), ("pre_break", "clean"))
BREAKS = (("2017-08-08", "break_2017_aug"), ("2019-07-04", "break_2019_jul"))
WINDOW_DAYS = 90


def load_raw() -> pd.DataFrame:
    df = read_raw_csv(config.RAW_LOAN_CSV, usecols=RAW_COLS, low_memory=False)
    df["LoanDate"] = parse_dates(df["LoanDate"])
    df = df[df["Country"].isin(config.COUNTRIES)].copy()
    df = df[df["LoanDate"].notna() & (df["LoanDate"] >= "2015-01-01") & (df["LoanDate"] < "2021-07-01")]
    df["regime"] = gender_regime(df["LoanDate"])
    df["known"] = df["Gender"].isin([config.GENDER_MALE, config.GENDER_FEMALE])
    df["female"] = df["Gender"].eq(config.GENDER_FEMALE)
    df = add_default_12m(df)
    df["new_customer"] = df["NewCreditCustomer"].map(_as_bool)
    return df


def _as_bool(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _mode_gender(codes: pd.Series) -> str:
    known = codes[codes.isin([config.GENDER_MALE, config.GENDER_FEMALE])]
    if known.empty:
        return "undefined"
    nuniq = known.nunique()
    if nuniq > 1:
        return "conflict"
    return "female" if int(known.iloc[0]) == config.GENDER_FEMALE else "male"


def person_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (user, regime), g in df.groupby(["UserName", "regime"], sort=False):
        rows.append({"UserName": user, "regime": regime, "code": _mode_gender(g["Gender"]), "n_loans": int(len(g))})
    wide = pd.DataFrame(rows).pivot(index="UserName", columns="regime", values="code")
    for col in ("pre_break", "sparse", "clean"):
        if col not in wide.columns:
            wide[col] = np.nan
    return wide


def transitions(wide: pd.DataFrame, country_of: pd.Series) -> pd.DataFrame:
    """country_of maps UserName to the modal country of that person's loans."""
    out = []
    labeled = wide.copy()
    labeled["country"] = labeled.index.map(country_of)
    slices = {"all": labeled}
    for country in ("EE", "FI", "ES"):
        slices[country] = labeled[labeled["country"] == country]
    slices["EE_FI"] = labeled[labeled["country"].isin(["EE", "FI"])]
    for slice_name, part in slices.items():
        for earlier, later in PAIRS:
            both = part[part[earlier].notna() & part[later].notna()]
            n = int(len(both))
            if n == 0:
                continue
            ct = pd.crosstab(both[earlier], both[later])
            for a in ct.index:
                for b in ct.columns:
                    out.append(
                        {
                            "slice": slice_name,
                            "earlier": earlier,
                            "later": later,
                            "from_code": a,
                            "to_code": b,
                            "n": int(ct.loc[a, b]),
                            "n_people": n,
                            "share": float(ct.loc[a, b] / n),
                        }
                    )
            # Among people female later and coded male or female earlier.
            later_f = both[both[later] == "female"]
            earlier_known = later_f[later_f[earlier].isin(["male", "female"])]
            out.append(
                {
                    "slice": slice_name,
                    "earlier": earlier,
                    "later": later,
                    "from_code": "SUMMARY_later_female_were_male",
                    "to_code": "female",
                    "n": int((earlier_known[earlier] == "male").sum()),
                    "n_people": int(len(earlier_known)),
                    "share": float((earlier_known[earlier] == "male").mean()) if len(earlier_known) else float("nan"),
                }
            )
            later_m = both[both[later] == "male"]
            earlier_known_m = later_m[later_m[earlier].isin(["male", "female"])]
            out.append(
                {
                    "slice": slice_name,
                    "earlier": earlier,
                    "later": later,
                    "from_code": "SUMMARY_later_male_were_female",
                    "to_code": "male",
                    "n": int((earlier_known_m[earlier] == "female").sum()),
                    "n_people": int(len(earlier_known_m)),
                    "share": float((earlier_known_m[earlier] == "female").mean()) if len(earlier_known_m) else float("nan"),
                }
            )
    return pd.DataFrame(out)


def _side_stats(part: pd.DataFrame) -> dict:
    known = part[part["known"]]
    eligible = part[part["eligible_12m"]]
    return {
        "n": int(len(part)),
        "share_female_known": float(known["female"].mean()) if len(known) else float("nan"),
        "share_undefined": float((~part["known"]).mean()) if len(part) else float("nan"),
        "median_age": float(part["Age"].median()) if part["Age"].notna().any() else float("nan"),
        "median_income": float(part["IncomeTotal"].median()) if part["IncomeTotal"].notna().any() else float("nan"),
        "share_new": float(part["new_customer"].mean()) if len(part) else float("nan"),
        "share_ee": float(part["Country"].eq("EE").mean()) if len(part) else float("nan"),
        "median_amount": float(part["Amount"].median()) if part["Amount"].notna().any() else float("nan"),
        "default_rate": float(eligible["default_12m"].mean()) if len(eligible) else float("nan"),
        "share_dependants_missing": float(part["NrOfDependants"].isna().mean()) if "NrOfDependants" in part else float("nan"),
    }


def jumps(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    slices = {
        "all": df,
        "EE": df[df["Country"] == "EE"],
        "FI": df[df["Country"] == "FI"],
        "ES": df[df["Country"] == "ES"],
        "EE_FI": df[df["Country"].isin(["EE", "FI"])],
    }
    for break_day, name in BREAKS:
        cut = pd.Timestamp(break_day)
        for slice_name, part in slices.items():
            bmask = (part["LoanDate"] >= cut - pd.Timedelta(days=WINDOW_DAYS)) & (part["LoanDate"] < cut)
            amask = (part["LoanDate"] >= cut) & (part["LoanDate"] < cut + pd.Timedelta(days=WINDOW_DAYS))
            b = _side_stats(part[bmask])
            a = _side_stats(part[amask])
            row = {"break": name, "slice": slice_name}
            for key in b:
                row[f"{key}_before"] = b[key]
                row[f"{key}_after"] = a[key]
                row[f"{key}_jump"] = a[key] - b[key] if pd.notna(a[key]) and pd.notna(b[key]) else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def mixture(df: pd.DataFrame) -> pd.DataFrame:
    eligible = df[df["eligible_12m"] & df["known"]].copy()
    eligible["sex"] = np.where(eligible["female"], "female", "male")
    rows = []
    for country in ("EE", "FI", "ES"):
        for regime in ("pre_break", "sparse", "clean"):
            part = eligible[(eligible["Country"] == country) & (eligible["regime"] == regime)]
            for sex, g in part.groupby("sex"):
                rows.append(
                    {
                        "country": country,
                        "regime": regime,
                        "sex": sex,
                        "n": int(len(g)),
                        "default_rate": float(g["default_12m"].mean()) if len(g) else float("nan"),
                        "median_age": float(g["Age"].median()) if g["Age"].notna().any() else float("nan"),
                        "median_income": float(g["IncomeTotal"].median()) if g["IncomeTotal"].notna().any() else float("nan"),
                        "share_of_known": float(len(g) / len(part)) if len(part) else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def _cell(mix: pd.DataFrame, country: str, regime: str, sex: str, col: str) -> float:
    hit = mix[(mix["country"] == country) & (mix["regime"] == regime) & (mix["sex"] == sex)]
    if hit.empty:
        return float("nan")
    return float(hit.iloc[0][col])


def mixture_weights(mix: pd.DataFrame) -> pd.DataFrame:
    """Implied hidden-women share among recorded men, from default or from the female share."""
    rows = []
    for country in ("EE", "FI"):
        f_pre = _cell(mix, country, "pre_break", "female", "share_of_known")
        f_sp = _cell(mix, country, "sparse", "female", "share_of_known")
        f_cl = _cell(mix, country, "clean", "female", "share_of_known")
        d_m_pre = _cell(mix, country, "pre_break", "male", "default_rate")
        d_f_pre = _cell(mix, country, "pre_break", "female", "default_rate")
        d_m_sp = _cell(mix, country, "sparse", "male", "default_rate")
        d_f_sp = _cell(mix, country, "sparse", "female", "default_rate")
        d_m_cl = _cell(mix, country, "clean", "male", "default_rate")
        d_f_cl = _cell(mix, country, "clean", "female", "default_rate")
        age_m_cl = _cell(mix, country, "clean", "male", "median_age")
        age_f_cl = _cell(mix, country, "clean", "female", "median_age")
        age_m_sp = _cell(mix, country, "sparse", "male", "median_age")
        inc_m_cl = _cell(mix, country, "clean", "male", "median_income")
        inc_f_cl = _cell(mix, country, "clean", "female", "median_income")
        inc_m_sp = _cell(mix, country, "sparse", "male", "median_income")

        def _h_share(benchmark: float, recorded: float) -> float:
            if not np.isfinite(benchmark) or not np.isfinite(recorded) or recorded >= 1:
                return float("nan")
            if benchmark <= recorded:
                return 0.0
            return float((benchmark - recorded) / (1.0 - recorded))

        def _h_level(true_m: float, true_f: float, obs_m: float) -> float:
            den = true_m - true_f
            if not np.isfinite(den) or abs(den) < 0.01 or not np.isfinite(obs_m):
                return float("nan")
            return float((true_m - obs_m) / den)

        rows.append(
            {
                "country": country,
                "h_share_vs_clean": _h_share(f_cl, f_sp),
                "h_share_vs_pre": _h_share(f_pre, f_sp),
                "h_default_vs_pre_rates": _h_level(d_m_pre, d_f_pre, d_m_sp),
                "h_default_vs_clean_rates": _h_level(d_m_cl, d_f_cl, d_m_sp),
                "h_age_vs_clean": _h_level(age_m_cl, age_f_cl, age_m_sp),
                "h_income_vs_clean": _h_level(inc_m_cl, inc_f_cl, inc_m_sp),
                "default_gap_pre": d_f_pre - d_m_pre,
                "default_gap_sparse": d_f_sp - d_m_sp,
                "default_gap_clean": d_f_cl - d_m_cl,
                "age_gap_clean_f_minus_m": age_f_cl - age_m_cl,
                "income_gap_clean_f_minus_m": inc_f_cl - inc_m_cl,
                "female_share_pre": f_pre,
                "female_share_sparse": f_sp,
                "female_share_clean": f_cl,
            }
        )
    return pd.DataFrame(rows)


def _proxy_matrix(df: pd.DataFrame, encoder: OneHotEncoder | None, medians: dict | None):
    num = df[PROXY_NUM].apply(pd.to_numeric, errors="coerce")
    if medians is None:
        medians = {c: float(num[c].median()) for c in PROXY_NUM}
    for col, med in medians.items():
        num[col] = num[col].fillna(med)
    num["IncomeTotal"] = np.log1p(num["IncomeTotal"].clip(lower=0))
    num["LiabilitiesTotal"] = np.log1p(num["LiabilitiesTotal"].clip(lower=0))
    cats = df[PROXY_CAT].astype("string").fillna("missing")
    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded = encoder.fit_transform(cats)
    else:
        encoded = encoder.transform(cats)
    x = np.column_stack([num.to_numpy(dtype=float), encoded])
    return x, encoder, medians


def _fit_proxy(x_train: np.ndarray, y_train: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    xs = scaler.fit_transform(x_train)
    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf.fit(xs, y_train)
    return scaler, clf


def proxy(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for country in ("EE", "FI"):
        clean = df[(df["Country"] == country) & (df["regime"] == "clean") & df["known"]].copy()
        sparse_men = df[
            (df["Country"] == country) & (df["regime"] == "sparse") & df["Gender"].eq(config.GENDER_MALE)
        ].copy()
        sparse_women = df[
            (df["Country"] == country) & (df["regime"] == "sparse") & df["Gender"].eq(config.GENDER_FEMALE)
        ].copy()
        if len(clean) < 200 or clean["female"].nunique() < 2:
            rows.append({"country": country, "note": "too_few_clean_labels", "n_clean": int(len(clean))})
            continue
        y = clean["female"].astype(int).to_numpy()
        x, encoder, medians = _proxy_matrix(clean, None, None)
        x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.25, random_state=0, stratify=y)
        scaler_ho, clf_ho = _fit_proxy(x_tr, y_tr)
        auc = float(roc_auc_score(y_te, clf_ho.predict_proba(scaler_ho.transform(x_te))[:, 1]))
        scaler, clf = _fit_proxy(x, y)

        def _mean_p(block: pd.DataFrame) -> float:
            if block.empty:
                return float("nan")
            xb, _, _ = _proxy_matrix(block, encoder, medians)
            return float(clf.predict_proba(scaler.transform(xb))[:, 1].mean())

        rows.append(
            {
                "country": country,
                "note": "ok",
                "n_clean": int(len(clean)),
                "n_sparse_men": int(len(sparse_men)),
                "n_sparse_women": int(len(sparse_women)),
                "holdout_auc": auc,
                "mean_p_sparse_men": _mean_p(sparse_men),
                "mean_p_sparse_women": _mean_p(sparse_women),
                "mean_p_clean_men": _mean_p(clean[y == 0]),
                "clean_female_share": float(y.mean()),
            }
        )
    return pd.DataFrame(rows)


def young_strata() -> pd.DataFrame:
    frame = pd.read_parquet(config.ANALYSIS_DIR / "analysis_frame.parquet")
    rows = []
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    for window in ("train", "oot", "covid"):
        part = frame[frame[f"is_{window}"]].reset_index(drop=True)
        scores = pd.read_parquet(config.ANALYSIS_DIR / "scores" / f"xgboost__{window}.parquet")
        if len(part) != len(scores):
            raise SystemExit(f"{window}: frame {len(part)} != scores {len(scores)}")
        part = part.copy()
        part["y_score"] = scores["y_score"].to_numpy(dtype=float)
        part["y_true"] = scores["y_true"].to_numpy()
        accept = part["y_score"].to_numpy()[:, None] < grid[None, :]
        mid = int(np.argmin(np.abs(accept.mean(0) - 0.5)))
        part["keep"] = accept[:, mid]
        part["young"] = assign_age_band(part["Age"].to_numpy()) == "under_25"
        ee = part[part["Country"] == "EE"].copy()
        ee["income_band"] = pd.qcut(ee["IncomeTotal"], 4, duplicates="drop").astype(str)
        ee["employment"] = ee["EmploymentDurationCurrentEmployer"].astype("string").fillna("missing")
        ee["customer"] = np.where(ee["NewCreditCustomer"].map(_as_bool), "new", "returning")

        def _gap(g: pd.DataFrame) -> tuple[float, int, int]:
            good = g["y_true"].to_numpy() == 0
            young = g["young"].to_numpy()
            keep = g["keep"].to_numpy()
            n_y = int((good & young).sum())
            n_o = int((good & ~young).sum())
            if n_y < 30 or n_o < 30:
                return float("nan"), n_y, n_o
            return float(keep[good & young].mean() - keep[good & ~young].mean()), n_y, n_o

        gap, ny, no = _gap(ee)
        rows.append({"window": window, "stratum": "all_EE", "level": "all", "young_eo": gap, "n_young_repay": ny, "n_older_repay": no})
        for col, name in (("customer", "customer"), ("employment", "employment"), ("income_band", "income_quartile")):
            for level, g in ee.groupby(col):
                gap, ny, no = _gap(g)
                rows.append(
                    {
                        "window": window,
                        "stratum": name,
                        "level": str(level),
                        "young_eo": gap,
                        "n_young_repay": ny,
                        "n_older_repay": no,
                    }
                )
    return pd.DataFrame(rows)


def _ee_share(frame: pd.DataFrame, scores: np.ndarray) -> tuple[float, float]:
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    accept = scores[:, None] < grid[None, :]
    mid = int(np.argmin(np.abs(accept.mean(0) - 0.5)))
    keep = accept[:, mid]
    ee = frame["Country"].to_numpy() == "EE"
    share = float(ee[keep].mean()) if keep.any() else float("nan")
    try:
        auc = float(roc_auc_score(frame["default_12m"].to_numpy(), scores))
    except ValueError:
        auc = float("nan")
    return share, auc


def country_channels() -> pd.DataFrame:
    frame = pd.read_parquet(config.ANALYSIS_DIR / "analysis_frame.parquet")
    base = [c for c in model_feature_columns() if c != config.COUNTRY_COL]
    specs = {
        "no_country": base,
        "no_country_no_history": [c for c in base if c not in HISTORY],
        "no_country_no_amount_duration": [c for c in base if c not in AMOUNT],
    }
    train = frame[frame["is_train"]]
    y = train["default_12m"].to_numpy()
    rows = []
    for name, cols in specs.items():
        model = get_model("logistic")
        model.fit(coerce_feature_frame(train, cols), y)
        for window in ("train", "oot", "covid"):
            part = frame[frame[f"is_{window}"]]
            scores = model.predict_proba(coerce_feature_frame(part, cols))
            share, auc = _ee_share(part, scores)
            rows.append({"spec": name, "window": window, "ee_share_kept": share, "auc": auc, "n": int(len(part))})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    wide = person_table(df)
    country_of = df.groupby("UserName")["Country"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    trans = transitions(wide, country_of)
    trans.to_csv(OUT / "gender_person_transitions.csv", index=False)
    jump = jumps(df)
    jump.to_csv(OUT / "gender_break_jumps.csv", index=False)
    mix = mixture(df)
    mix.to_csv(OUT / "gender_mixture_cells.csv", index=False)
    weights = mixture_weights(mix)
    weights.to_csv(OUT / "gender_mixture_weights.csv", index=False)
    prox = proxy(df)
    prox.to_csv(OUT / "gender_proxy.csv", index=False)
    young = young_strata()
    young.to_csv(OUT / "age_ee_young_strata.csv", index=False)
    channels = country_channels()
    channels.to_csv(OUT / "country_channel_logistic.csv", index=False)
    print(f"wrote {OUT}")
    summary = trans[trans["from_code"].astype(str).str.startswith("SUMMARY") & trans["slice"].isin(["EE", "FI", "EE_FI"])]
    print(summary.to_string(index=False))
    print("--- jumps EE_FI female share ---")
    show = jump[jump["slice"] == "EE_FI"][
        ["break", "share_female_known_jump", "median_age_jump", "median_income_jump", "share_new_jump", "median_amount_jump", "default_rate_jump", "share_dependants_missing_jump"]
    ]
    print(show.to_string(index=False))
    print("--- mixture weights ---")
    print(weights.to_string(index=False))
    print("--- proxy ---")
    print(prox.to_string(index=False))


if __name__ == "__main__":
    main()
