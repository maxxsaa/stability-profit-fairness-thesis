#!/usr/bin/env python3
"""Cluster intervals, score PSI, and the three robustness audits.

Loads the loan file once. Rewrites score files so each row keeps borrower
descriptors, then writes the new tables under outputs/analysis/. Does not refit
the main models: those predictions are checked against the saved scores first.
The recorded-gender-sample check is the one place that refits: it reproduces
the earlier design that dropped loans without a recorded gender.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.attributes import get_attribute  # noqa: E402
from src.data import build_analysis_frame, load_raw  # noqa: E402
from src.evaluation.age_bands import age_equal_opportunity  # noqa: E402
from src.evaluation.cluster_bootstrap import (  # noqa: E402
    bootstrap_paired,
    summarize_contrasts,
    summarize_intervals,
)
from src.evaluation.prespecified import point_metrics, sample_sizes  # noqa: E402
from src.evaluation.psi import population_stability_index  # noqa: E402
from src.evaluation.report import write_json  # noqa: E402
from src.features import coerce_feature_frame, model_feature_columns  # noqa: E402
from src.io_artifacts import borrower_columns, load_model, load_scores, save_scores  # noqa: E402
from src.models import get_model  # noqa: E402
from src.windows import list_windows  # noqa: E402

WINDOWS = ("train", "oot", "covid")
H1_PAIRS = (("covid", "train"), ("covid", "oot"), ("oot", "train"))
ADAPT_PAIRS = (("train_plus_oot", "train_only"), ("oot_only", "train_only"))
COMPARE_KEYS = ("auc", "mid_eod_abs", "cof_0.05_acc50_cost", "cof_0.02_acc50_cost")


def _amount(part: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(part["Amount"], errors="coerce").fillna(0).to_numpy()


def _predict(model, part: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    return model.predict_proba(coerce_feature_frame(part, feature_cols))


def _scores_or_saved(
    model,
    part: pd.DataFrame,
    feature_cols: list[str],
    old: pd.DataFrame,
    label: str,
) -> np.ndarray:
    """Use a rescore when it matches the saved file; otherwise keep the saved scores.

    Username attachment then follows the saved row order, which is the order
    the original pipeline wrote.
    """
    if len(old) != len(part):
        raise RuntimeError(f"{label}: saved n={len(old)} but frame n={len(part)}")
    try:
        scores = _predict(model, part, feature_cols)
    except Exception as exc:
        print(f"  {label}: rescore failed ({exc}); keeping saved scores", flush=True)
        return old["y_score"].to_numpy()
    delta = float(np.max(np.abs(old["y_score"].to_numpy() - scores)))
    print(f"  {label}: max |score change|={delta:.3e}  n={len(part):,}", flush=True)
    if delta > 1e-4:
        print(f"  {label}: keeping saved scores and attaching ids by row order", flush=True)
        return old["y_score"].to_numpy()
    return scores


def attach_borrower_ids(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Store username and age on each saved score row."""
    attr = get_attribute()
    print("\n=== Attach username and age ===", flush=True)
    for model_name in config.CLUSTER_BOOTSTRAP_MODELS:
        model = load_model(model_name, "train_only")
        for window in list_windows():
            part = df[df[f"is_{window}"]].copy()
            old = load_scores(model_name, window)
            scores = _scores_or_saved(model, part, feature_cols, old, f"{model_name}/{window}")
            save_scores(
                model=model_name,
                window=window,
                y_true=part["default_12m"].to_numpy(),
                y_score=scores,
                sensitive=attr.encoded(part),
                amount=_amount(part),
                extra=borrower_columns(part, id_prefix=window),
            )
        eval_df = df[df["is_covid"]].copy()
        for policy in config.ADAPTATION_TRAIN_WINDOWS:
            adapted = load_model(model_name, policy)
            tag = f"{model_name}__adapt_{policy}"
            old = load_scores(tag, "covid")
            scores = _scores_or_saved(adapted, eval_df, feature_cols, old, f"{tag}/covid")
            save_scores(
                model=tag,
                window="covid",
                y_true=eval_df["default_12m"].to_numpy(),
                y_score=scores,
                sensitive=attr.encoded(eval_df),
                amount=_amount(eval_df),
                extra=borrower_columns(eval_df, id_prefix=f"covid_{policy}"),
            )


def write_psi() -> pd.DataFrame:
    print("\n=== Population stability index ===", flush=True)
    rows = []
    for model in config.CLUSTER_BOOTSTRAP_MODELS:
        reference = load_scores(model, "train")["y_score"].to_numpy()
        for window in WINDOWS:
            current = load_scores(model, window)["y_score"].to_numpy()
            if window == "train":
                psi, n_bins = 0.0, 10
                ks_stat, ks_p = 0.0, 1.0
            else:
                psi, n_bins = population_stability_index(reference, current)
                ks_stat, ks_p = stats.ks_2samp(reference, current)
            rows.append(
                {
                    "model": model,
                    "window": window,
                    "reference": "train",
                    "n": int(len(current)),
                    "psi_vs_train": psi,
                    "psi_bins": n_bins,
                    "ks_vs_train": float(ks_stat),
                    "ks_pvalue_vs_train": float(ks_p),
                }
            )
            print(f"  {model}/{window}: PSI={psi:.3f}  KS={float(ks_stat):.3f}", flush=True)
    out = pd.DataFrame(rows)
    path = config.ANALYSIS_DIR / "score_psi.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path}")
    return out


def _sample_rows(model: str, frames: dict[str, pd.DataFrame]) -> list[dict]:
    sets = {name: set(frame["username"].astype(str)) for name, frame in frames.items()}
    rows = []
    for name, frame in frames.items():
        row = sample_sizes(frame)
        others = set().union(*(sets[other] for other in sets if other != name))
        row["model"] = model
        row["window"] = name
        row["share_users_also_in_another_window"] = (
            len(sets[name] & others) / len(sets[name]) if sets[name] else float("nan")
        )
        rows.append(row)
    return rows


def write_cluster_bootstrap() -> None:
    print("\n=== Cluster bootstrap ===", flush=True)
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    contrasts: list[dict] = []
    sizes: list[dict] = []
    used = {}
    for model in config.CLUSTER_BOOTSTRAP_MODELS:
        frames = {window: load_scores(model, window) for window in WINDOWS}
        sizes.extend(_sample_rows(model, frames))
        print(f"  {model} windows, n_boot={config.CLUSTER_BOOTSTRAP_N}", flush=True)
        points, arrays, n_used = bootstrap_paired(frames)
        used[f"{model}_windows"] = n_used
        print(f"    successful replicates: {n_used}", flush=True)
        summaries.extend(summarize_intervals(points, arrays, group=model))
        contrasts.extend(summarize_contrasts(points, arrays, H1_PAIRS, group=model))

        adapted = {
            policy: load_scores(f"{model}__adapt_{policy}", "covid")
            for policy in config.ADAPTATION_TRAIN_WINDOWS
        }
        print(f"  {model} adaptation", flush=True)
        points_a, arrays_a, n_used_a = bootstrap_paired(
            adapted,
            seed=config.CLUSTER_BOOTSTRAP_SEED + 1,
        )
        used[f"{model}_adaptation"] = n_used_a
        print(f"    successful replicates: {n_used_a}", flush=True)
        summaries.extend(summarize_intervals(points_a, arrays_a, group=f"{model}_adaptation"))
        contrasts.extend(
            summarize_contrasts(points_a, arrays_a, ADAPT_PAIRS, group=f"{model}_adaptation")
        )

    summary_df = pd.DataFrame(summaries)
    contrast_df = pd.DataFrame(contrasts)
    size_df = pd.DataFrame(sizes)
    summary_path = config.ANALYSIS_DIR / "cluster_bootstrap_summary.csv"
    contrast_path = config.ANALYSIS_DIR / "cluster_bootstrap_contrasts.csv"
    size_path = config.ANALYSIS_DIR / "cluster_bootstrap_sample_sizes.csv"
    summary_df.to_csv(summary_path, index=False)
    contrast_df.to_csv(contrast_path, index=False)
    size_df.to_csv(size_path, index=False)
    write_json(
        config.ANALYSIS_DIR / "cluster_bootstrap_meta.json",
        {
            "n_boot_requested": config.CLUSTER_BOOTSTRAP_N,
            "n_boot_used": used,
            "seed_windows": config.CLUSTER_BOOTSTRAP_SEED,
            "seed_adaptation": config.CLUSTER_BOOTSTRAP_SEED + 1,
            "sampling": (
                "Usernames are drawn with replacement from the union of borrowers "
                "in the samples being compared. A drawn username contributes every "
                "loan that username has in a sample, repeated if drawn more than once. "
                "Differences use the same draw, so borrowers who appear in two "
                "windows stay paired. The model is frozen."
            ),
            "metrics": list(COMPARE_KEYS),
            "contrasts_windows": [f"{a}_minus_{b}" for a, b in H1_PAIRS],
            "contrasts_adaptation": [f"{a}_minus_{b}" for a, b in ADAPT_PAIRS],
            "cof": "Utility sacrificed to reach |EOD| <= target among keep rates >= 50%.",
            "psi_note": "PSI 0.10 and 0.25 are monitoring rules of thumb, not tests.",
        },
    )
    print(f"Wrote {contrast_path}")


def _metric_row(model: str, window: str, variant: str, scores_or_metrics: dict, n: int) -> dict:
    row = {"model": model, "window": window, "variant": variant, "n": n}
    for key in COMPARE_KEYS:
        row[key] = scores_or_metrics[key]
    if "mid_eod_signed" in scores_or_metrics:
        row["mid_eod_signed"] = scores_or_metrics["mid_eod_signed"]
    return row


def write_gender2_audit(df_all: pd.DataFrame, feature_cols: list[str]) -> None:
    print("\n=== Gender = 2 audit ===", flush=True)
    count_rows = []
    for window in WINDOWS:
        part = df_all[df_all[f"is_{window}"]]
        n = len(part)
        for gender, n_g in part[config.GENDER_COL].value_counts(dropna=False).items():
            count_rows.append(
                {
                    "window": window,
                    "gender": gender,
                    "n": int(n_g),
                    "share": float(n_g / n) if n else float("nan"),
                }
            )
    counts = pd.DataFrame(count_rows)
    counts_path = config.ANALYSIS_DIR / "gender2_counts.csv"
    counts.to_csv(counts_path, index=False)
    print(counts.to_string(index=False), flush=True)

    # Primary: model fit on the full training book, evaluated on the full window.
    # known_eval: same model, cutoff and metrics computed on recorded-gender loans only.
    # known_sample: the earlier design, model fit and evaluated on recorded-gender loans only.
    compare_rows = []
    for model_name in config.CLUSTER_BOOTSTRAP_MODELS:
        print(f"  refit {model_name} on recorded-gender loans only", flush=True)
        train = df_all[df_all["is_train"] & df_all["gender_known"]].copy()
        model = get_model(model_name)
        model.fit(coerce_feature_frame(train, feature_cols), train["default_12m"].to_numpy())
        for window in WINDOWS:
            part_all = df_all[df_all[f"is_{window}"]].copy()
            part = part_all[part_all["gender_known"]].copy()
            refit = point_metrics(
                part["default_12m"].to_numpy(),
                _predict(model, part, feature_cols),
                part[config.GENDER_COL].to_numpy(),
                _amount(part),
            )
            primary_scores = load_scores(model_name, window)
            primary = point_metrics(
                primary_scores["y_true"].to_numpy(),
                primary_scores["y_score"].to_numpy(),
                primary_scores["sensitive"].to_numpy(),
                primary_scores["amount"].to_numpy(),
            )
            known = primary_scores["sensitive"].isin(config.GENDER_LEVELS_PRIMARY).to_numpy()
            known_eval = point_metrics(
                primary_scores["y_true"].to_numpy()[known],
                primary_scores["y_score"].to_numpy()[known],
                primary_scores["sensitive"].to_numpy()[known],
                primary_scores["amount"].to_numpy()[known],
            )
            compare_rows.append(_metric_row(model_name, window, "primary_full_book", primary, len(primary_scores)))
            compare_rows.append(_metric_row(model_name, window, "full_model_known_eval", known_eval, int(known.sum())))
            compare_rows.append(_metric_row(model_name, window, "known_gender_sample", refit, len(part)))
    compare = pd.DataFrame(compare_rows)
    compare_path = config.ANALYSIS_DIR / "gender2_refit_compare.csv"
    compare.to_csv(compare_path, index=False)
    print(f"Wrote {counts_path}")
    print(f"Wrote {compare_path}")


def _mask_dates(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    dates = pd.to_datetime(df["LoanDate"], errors="coerce")
    return (dates >= start) & (dates < end)


def write_window_boundary(df: pd.DataFrame, feature_cols: list[str]) -> None:
    print("\n=== Window boundary (COVID start minus one month) ===", flush=True)
    slices = {
        "train": _mask_dates(df, config.TRAIN_START, config.TRAIN_END),
        "oot": _mask_dates(df, config.OOT_START, config.OOT_END),
        "covid": _mask_dates(df, config.COVID_START, config.COVID_END),
        "oot_shifted": _mask_dates(df, config.OOT_START, config.BOUNDARY_OOT_END),
        "covid_shifted": _mask_dates(df, config.BOUNDARY_COVID_START, config.COVID_END),
    }
    rows = []
    attr = get_attribute()
    for model_name in config.CLUSTER_BOOTSTRAP_MODELS:
        model = load_model(model_name, "train_only")
        covered = slices["train"] | slices["oot"] | slices["covid"]
        base = df.loc[covered].copy()
        base["y_score"] = _predict(model, base, feature_cols)
        base["sensitive"] = attr.encoded(base)
        base["amount_filled"] = _amount(base)
        for name, mask in slices.items():
            part = base.loc[mask.loc[base.index]].copy()
            metrics = point_metrics(
                part["default_12m"].to_numpy(),
                part["y_score"].to_numpy(),
                part["sensitive"].to_numpy(),
                part["amount_filled"].to_numpy(),
            )
            variant = "primary" if name in WINDOWS else config.BOUNDARY_SHIFT_NAME
            rows.append(_metric_row(model_name, name, variant, metrics, len(part)))
            print(
                f"  {model_name}/{name}: auc={metrics['auc']:.3f}  "
                f"|EOD|={metrics['mid_eod_abs']:.3f}  "
                f"CoF@0.05={metrics['cof_0.05_acc50_cost']:.2f}",
                flush=True,
            )
    out = pd.DataFrame(rows)
    path = config.ANALYSIS_DIR / "window_boundary_compare.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path}")


def write_age_eo() -> None:
    print("\n=== Age-band equal opportunity at ~50% keep ===", flush=True)
    details = []
    gaps = []
    for model in config.CLUSTER_BOOTSTRAP_MODELS:
        for window in WINDOWS:
            scores = load_scores(model, window)
            detail, gap = age_equal_opportunity(
                scores["y_true"].to_numpy(),
                scores["y_score"].to_numpy(),
                scores["age"].to_numpy(),
            )
            detail.insert(0, "window", window)
            detail.insert(0, "model", model)
            details.append(detail)
            gap.update({"model": model, "window": window})
            gaps.append(gap)
            print(
                f"  {model}/{window}: max-min EO among goods={gap['eo_max_min']:.3f}  "
                f"bands used={gap['n_bands_used']}",
                flush=True,
            )
    detail_path = config.ANALYSIS_DIR / "age_eo_acc50.csv"
    gap_path = config.ANALYSIS_DIR / "age_eo_gap.csv"
    pd.concat(details, ignore_index=True).to_csv(detail_path, index=False)
    pd.DataFrame(gaps).to_csv(gap_path, index=False)
    write_json(
        config.ANALYSIS_DIR / "age_eo_meta.json",
        {
            "bands": [
                {"lo": lo, "hi": hi, "name": name} for lo, hi, name in config.AGE_BANDS
            ],
            "min_goods": config.AGE_EO_MIN_GOODS,
            "note": (
                "Age is already a model feature. Equal opportunity here is the "
                "gap in keep rates among non-defaults across age bands at the "
                "threshold closest to a 50% keep. It is not the gender result."
            ),
        },
    )
    print(f"Wrote {gap_path}")


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading loans…", flush=True)
    raw = load_raw()
    df_all = build_analysis_frame(raw, require_gender_01=False)
    print(
        f"Eligible rows={len(df_all):,}  recorded-gender rows={int(df_all['gender_known'].sum()):,}",
        flush=True,
    )
    feature_cols = model_feature_columns()
    attach_borrower_ids(df_all, feature_cols)
    write_psi()
    write_cluster_bootstrap()
    write_gender2_audit(df_all, feature_cols)
    write_window_boundary(df_all, feature_cols)
    write_age_eo()
    print("\nDone.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
