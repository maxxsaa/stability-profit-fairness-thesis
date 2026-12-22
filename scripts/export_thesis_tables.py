#!/usr/bin/env python3
"""Export thesis-ready summary tables from existing analysis artefacts.

Does not recompute models — reads outputs/analysis/*.csv|json and writes
outputs/analysis/thesis_tables/{table_*.csv, TABLES.md}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def table_cohort(out: Path) -> pd.DataFrame:
    summary = _load_json(config.ANALYSIS_DIR / "analysis_summary.json") or {}
    comp = pd.read_csv(config.ANALYSIS_DIR / "composition_by_window.csv")
    rows = []
    for _, r in comp.iterrows():
        rows.append(
            {
                "window": r["window"],
                "n": int(r["n"]),
                "default_rate": round(float(r["default_rate"]), 4),
                "share_female": round(float(r["share_female"]), 4),
                "share_male": round(float(r["share_male"]), 4),
                "share_gender_undefined": round(float(r["share_gender_undefined"]), 4),
                "mean_amount": round(float(r["mean_amount"]), 1),
                "default_rate_male": round(float(r["default_rate_male"]), 4),
                "default_rate_female": round(float(r["default_rate_female"]), 4),
                "share_country_EE": round(float(r.get("share_country_EE", float("nan"))), 4),
                "share_country_FI": round(float(r.get("share_country_FI", float("nan"))), 4),
                "share_country_ES": round(float(r.get("share_country_ES", float("nan"))), 4),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "table1_cohort_by_window.csv", index=False)
    meta = {
        "total_n": summary.get("n_rows"),
        "overall_default_rate": summary.get("default_12m_rate"),
        "note": (
            "Granted loans with 12m default label, all gender codes. "
            "Female / male shares are among loans with a recorded gender."
        ),
    }
    (out / "table1_meta.json").write_text(json.dumps(meta, indent=2))
    return df


def table_performance(out: Path) -> pd.DataFrame:
    frontier = _load_json(config.ANALYSIS_DIR / "frontier_window_summary.json") or []
    cal = pd.read_csv(config.ANALYSIS_DIR / "calibration_by_window.csv")
    rows = []
    for fr in frontier:
        m, w = fr["model"], fr["window"]
        cal_row = cal[(cal["model"] == m) & (cal["window"] == w)]
        c = cal_row.iloc[0].to_dict() if len(cal_row) else {}
        rows.append(
            {
                "model": m,
                "window": w,
                "n": fr.get("n_window"),
                "auc": round(float(fr["auc"]), 4),
                "mid_accept_rate": round(float(fr["mid_accept_rate"]), 4),
                "mid_|EOD|": round(float(fr["mid_fairness_abs_eod"]), 4),
                "mid_profit_mean": round(float(fr["mid_profit_mean"]), 2),
                "mid_accepted_default_rate": round(
                    float(fr.get("mid_accepted_default_rate", float("nan"))), 4
                ),
                "best_profit_mean": round(float(fr["best_profit_mean"]), 2),
                "calibration_gap": round(float(c.get("calibration_gap_mean", float("nan"))), 4),
                "brier": round(float(c.get("brier", float("nan"))), 4),
            }
        )
    df = pd.DataFrame(rows).sort_values(["model", "window"])
    df.to_csv(out / "table2_performance_by_window.csv", index=False)
    return df


def table_cof(out: Path, model: str = "xgboost", floor: str = "acc50") -> pd.DataFrame:
    levels = config.ANALYSIS_DIR / f"cost_of_fairness_levels_{model}_{floor}.csv"
    pct = config.ANALYSIS_DIR / f"cost_of_fairness_pct_{model}_{floor}.csv"
    delta = config.ANALYSIS_DIR / f"cost_of_fairness_delta_{model}_{floor}.csv"
    if not levels.exists():
        return pd.DataFrame()
    lev = pd.read_csv(levels)
    pct_df = pd.read_csv(pct) if pct.exists() else None
    rows = []
    for _, r in lev.iterrows():
        t = float(r["target_fairness_abs"])
        row = {"model": model, "min_accept": 0.5 if floor == "acc50" else 0.7, "target_|EOD|": t}
        for w in ("train", "oot", "covid"):
            if w in r:
                row[f"util_{w}"] = round(float(r[w]), 2)
        if pct_df is not None:
            pr = pct_df[pct_df["target_fairness_abs"] == t]
            if len(pr):
                for w in ("train", "oot", "covid"):
                    if w in pr.columns:
                        row[f"cof_pct_{w}"] = round(float(pr.iloc[0][w]), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"table3_cof_{model}_{floor}.csv", index=False)
    if delta.exists():
        pd.read_csv(delta).to_csv(out / f"table3_cof_delta_{model}_{floor}.csv", index=False)
    return df


def table_adaptation(out: Path) -> pd.DataFrame:
    adap = _load_json(config.ANALYSIS_DIR / "adaptation_summary.json") or []
    df = pd.DataFrame(adap)
    if df.empty:
        return df
    keep = [
        c
        for c in (
            "model",
            "train_policy",
            "n_train",
            "n_eval",
            "auc",
            "mid_accept_rate",
            "mid_fairness_abs",
            "mid_profit_mean",
            "best_profit_mean",
        )
        if c in df.columns
    ]
    df = df[keep].copy()
    for c in ("auc", "mid_accept_rate", "mid_fairness_abs"):
        if c in df.columns:
            df[c] = df[c].map(lambda x: round(float(x), 4))
    for c in ("mid_profit_mean", "best_profit_mean"):
        if c in df.columns:
            df[c] = df[c].map(lambda x: round(float(x), 2))
    df.to_csv(out / "table4_adaptation_covid.csv", index=False)
    return df


def table_bootstrap_highlights(out: Path) -> pd.DataFrame:
    path = config.ANALYSIS_DIR / "bootstrap_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    boot = pd.read_csv(path)
    # Keep key metrics for xgboost
    metrics = {"auc", "mid_eod_abs", "cof_abs_0.02", "cof_pct_0.02", "mid_profit_mean"}
    # column names may vary — filter flexibly
    mask = boot["model"].eq("xgboost") if "model" in boot.columns else slice(None)
    sub = boot.loc[mask].copy() if not isinstance(mask, slice) else boot.copy()
    if "metric" in sub.columns:
        interesting = sub[
            sub["metric"].str.contains("auc|eod|cof|profit", case=False, na=False)
        ]
    else:
        interesting = sub
    interesting.to_csv(out / "table5_bootstrap_xgboost.csv", index=False)
    return interesting


def write_markdown(
    out: Path,
    t1: pd.DataFrame,
    t2: pd.DataFrame,
    t3: pd.DataFrame,
    t4: pd.DataFrame,
) -> None:
    def block(title: str, df: pd.DataFrame) -> str:
        body = df.to_string(index=False) if not df.empty else "_missing_"
        return f"## {title}\n\n{body}\n"

    text = "\n".join(
        [
            "# Thesis summary tables (auto-exported)",
            "",
            "Generated by `scripts/export_thesis_tables.py` from `outputs/analysis/`.",
            "Numbers are first-pass lab results — not final chapter copy.",
            "",
            block("Table 1 — Cohort by window", t1),
            block("Table 2 — Performance / mid-accept fairness–utility", t2),
            block("Table 3 — Cost of fairness (XGBoost, accept ≥ 50%)", t3),
            block("Table 4 — Adaptation on COVID eval", t4),
            "## Reading notes",
            "",
            "- Compare windows with **profit_mean**, not totals (COVID N is smaller).",
            "- CoF % is `100 * cost / |best_util|` under the volume floor.",
            "- No causal COVID claim — associative regime comparison only.",
            "- Tables 6–10 are the October validation pass (people as the resample unit).",
            "",
        ]
    )
    (out / "TABLES.md").write_text(text)


def _export_if_present(src_name: str, dest_name: str, out: Path) -> pd.DataFrame | None:
    path = config.ANALYSIS_DIR / src_name
    if not path.exists():
        print(f"skip {src_name} (not produced yet)")
        return None
    df = pd.read_csv(path)
    df.to_csv(out / dest_name, index=False)
    return df


def main() -> int:
    out = config.ANALYSIS_DIR / "thesis_tables"
    out.mkdir(parents=True, exist_ok=True)

    required = [
        "analysis_summary.json",
        "composition_by_window.csv",
        "frontier_window_summary.json",
        "calibration_by_window.csv",
    ]
    missing = [r for r in required if not (config.ANALYSIS_DIR / r).exists()]
    if missing:
        print("Missing artefacts:", ", ".join(missing))
        print("Run the analysis funnel first (see HOW_TO_ANALYZE.md).")
        return 1

    t1 = table_cohort(out)
    t2 = table_performance(out)
    t3 = table_cof(out, "xgboost", "acc50")
    table_cof(out, "xgboost", "acc70")
    table_cof(out, "logistic", "acc50")
    t4 = table_adaptation(out)
    table_bootstrap_highlights(out)
    _export_if_present("cluster_bootstrap_contrasts.csv", "table6_cluster_contrasts.csv", out)
    _export_if_present("cluster_bootstrap_sample_sizes.csv", "table6b_cluster_sample_sizes.csv", out)
    _export_if_present("score_psi.csv", "table7_score_psi.csv", out)
    _export_if_present("gender2_counts.csv", "table8_gender2_counts.csv", out)
    _export_if_present("gender2_refit_compare.csv", "table8b_gender2_refit.csv", out)
    _export_if_present("window_boundary_compare.csv", "table9_window_boundary.csv", out)
    _export_if_present("age_eo_acc50.csv", "table10_age_eo_detail.csv", out)
    _export_if_present("age_eo_gap.csv", "table10b_age_eo_gap.csv", out)
    _export_if_present("gender_slices_by_customer.csv", "table13_gender_by_customer.csv", out)
    _export_if_present("gender_slices_oot_regime.csv", "table13b_gender_oot_regime.csv", out)
    _export_if_present("gender_6m_by_quarter.csv", "table13c_gender_6m_quarter.csv", out)
    _export_if_present("age_young_by_window.csv", "table14_age_young_by_window.csv", out)
    _export_if_present("age_young_within_gender.csv", "table14b_age_young_within_gender.csv", out)
    _export_if_present("age_young_by_customer.csv", "table14c_age_young_by_customer.csv", out)
    _export_if_present("age_young_cof.csv", "table14d_age_young_cof.csv", out)
    write_markdown(out, t1, t2, t3, t4)

    print(f"Wrote thesis tables under {out}")
    for p in sorted(out.glob("*")):
        print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
