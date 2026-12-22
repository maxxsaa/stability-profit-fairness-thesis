#!/usr/bin/env python3
"""Matched accept-rate slices, composition reweighting, and score-shift diagnostics.

Reads saved frontiers/scores; writes CSVs + figures under outputs/analysis/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.frontier import accept_mask_from_scores  # noqa: E402
from src.evaluation.report import write_json  # noqa: E402
from src.io_artifacts import load_scores  # noqa: E402
from src.metrics import get_fairness_metric, get_profit_metric  # noqa: E402

WINDOWS = ("train", "oot", "covid")
TARGET_ACCEPT = 0.50
BAND = 0.05  # keep points with accept in [0.45, 0.55]


def _fair_col(df: pd.DataFrame) -> str:
    if "fairness_abs__equal_opportunity" in df.columns:
        return "fairness_abs__equal_opportunity"
    return "fairness_abs"


def matched_accept_slice(frontiers: pd.DataFrame) -> pd.DataFrame:
    """For each model-window, take frontier points near 50% accept."""
    fair_col = _fair_col(frontiers)
    rows = []
    for (model, window), g in frontiers.groupby(["model", "window"]):
        band = g[
            (g["accept_rate"] >= TARGET_ACCEPT - BAND)
            & (g["accept_rate"] <= TARGET_ACCEPT + BAND)
        ].copy()
        if band.empty:
            # fallback: closest accept rate to 50%
            idx = (g["accept_rate"] - TARGET_ACCEPT).abs().idxmin()
            band = g.loc[[idx]].copy()
            band["in_band"] = False
        else:
            band["in_band"] = True
        # summarize: mean and best-util within band
        for _, r in band.iterrows():
            rows.append(
                {
                    "model": model,
                    "window": window,
                    "threshold": r["threshold"],
                    "accept_rate": r["accept_rate"],
                    "fairness_abs_eod": r[fair_col],
                    "profit_mean": r["profit_mean"],
                    "accepted_default_rate": r.get("accepted_default_rate", float("nan")),
                    "in_band": bool(r["in_band"]),
                    "n_accepted": r.get("n_accepted", float("nan")),
                }
            )
    detail = pd.DataFrame(rows)

    # one representative row per model×window: closest to 50% accept
    reps = []
    for (model, window), g in detail.groupby(["model", "window"]):
        idx = (g["accept_rate"] - TARGET_ACCEPT).abs().idxmin()
        r = g.loc[idx].to_dict()
        r["role"] = "closest_to_50pct"
        reps.append(r)
    # also best profit_mean within band points
    for (model, window), g in detail.groupby(["model", "window"]):
        band = g[g["in_band"]] if g["in_band"].any() else g
        idx = band["profit_mean"].idxmax()
        r = band.loc[idx].to_dict()
        r["role"] = "best_util_in_band"
        reps.append(r)
    return detail, pd.DataFrame(reps)


def score_shift_stats(model: str = "xgboost") -> tuple[pd.DataFrame, Path]:
    """Kolmogorov-Smirnov and summary checks of score distributions across windows."""
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scores = {w: load_scores(model, w) for w in WINDOWS}
    rows = []
    base = scores["train"]["y_score"].to_numpy()
    for w in WINDOWS:
        s = scores[w]["y_score"].to_numpy()
        y = scores[w]["y_true"].to_numpy()
        ks = stats.ks_2samp(base, s) if w != "train" else (0.0, 1.0)
        rows.append(
            {
                "model": model,
                "window": w,
                "n": len(s),
                "mean_score": float(s.mean()),
                "median_score": float(np.median(s)),
                "p10": float(np.quantile(s, 0.10)),
                "p90": float(np.quantile(s, 0.90)),
                "mean_y": float(y.mean()),
                "ks_vs_train": float(ks[0]) if w != "train" else 0.0,
                "ks_pvalue_vs_train": float(ks[1]) if w != "train" else 1.0,
                "auc": float(roc_auc_score(y, s)),
            }
        )

    # histogram figure
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    colors = {"train": "#4C78A8", "oot": "#F58518", "covid": "#54A24B"}
    for w in WINDOWS:
        s = scores[w]["y_score"].to_numpy()
        ax.hist(
            s,
            bins=40,
            density=True,
            histtype="step",
            linewidth=1.8,
            label=w,
            color=colors[w],
        )
    ax.set_xlabel("Predicted PD")
    ax.set_ylabel("Density")
    ax.set_title(f"{model}: score distribution by window")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = fig_dir / f"score_shift_hist_{model}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return pd.DataFrame(rows), path


def mix_probe(model: str = "xgboost") -> pd.DataFrame:
    """Reweight OOT/COVID to match the train gender mix; recompute mid-accept metrics.

    Descriptive only — not a causal identification of mix effects.
    """
    train = load_scores(model, "train")
    train_known = train["sensitive"].isin([0, 1])
    target_female = float((train.loc[train_known, "sensitive"] == 1).mean())
    profit = get_profit_metric(
        config.PRIMARY_PROFIT_METRIC,
        margin_rate=config.UTILITY_MARGIN_RATE,
        lgd=config.UTILITY_LGD,
    )
    fair = get_fairness_metric(config.PRIMARY_FAIRNESS_METRIC)

    rows = []
    for window in ("oot", "covid"):
        sc = load_scores(model, window)
        y = sc["y_true"].to_numpy()
        p = sc["y_score"].to_numpy()
        sens = sc["sensitive"].to_numpy()
        amount = sc["amount"].to_numpy()

        # Reweight recorded men and women to the training female share among
        # recorded loans; undefined-gender loans keep weight 1.
        known = (sens == 0) | (sens == 1)
        p_f = float((sens[known] == 1).mean())
        p_m = 1.0 - p_f
        w_f = target_female / max(p_f, 1e-6)
        w_m = (1.0 - target_female) / max(p_m, 1e-6)
        weights = np.where(sens == 1, w_f, np.where(sens == 0, w_m, 1.0))

        # pick threshold closest to 50% *weighted* accept
        best_t, best_diff = None, 1e9
        for t in config.THRESHOLD_GRID:
            acc = accept_mask_from_scores(p, t)
            # weighted accept rate
            ar = float(np.average(acc.astype(float), weights=weights))
            d = abs(ar - TARGET_ACCEPT)
            if d < best_diff:
                best_diff, best_t = d, t

        acc = accept_mask_from_scores(p, best_t)
        y_pred = acc.astype(int)
        # unweighted metrics at that threshold (for comparability)
        f_res = fair.gap(y, y_pred, sens)
        p_res = profit.portfolio_value(y_true=y, y_score=p, accept_mask=acc, amount=amount)

        # weighted EO: rates among goods with weights
        good = y == 0
        rates = {}
        for g, label in ((0, "male"), (1, "female")):
            m = good & (sens == g)
            if not m.any():
                rates[label] = float("nan")
                continue
            rates[label] = float(
                np.average(y_pred[m].astype(float), weights=weights[m])
            )
        weighted_eod = rates["female"] - rates["male"]

        # baseline unweighted closest-to-50% for comparison
        base_t, base_diff = None, 1e9
        for t in config.THRESHOLD_GRID:
            ar = float(accept_mask_from_scores(p, t).mean())
            d = abs(ar - TARGET_ACCEPT)
            if d < base_diff:
                base_diff, base_t = d, t
        acc_b = accept_mask_from_scores(p, base_t)
        f_base = fair.gap(y, acc_b.astype(int), sens)
        p_base = profit.portfolio_value(
            y_true=y, y_score=p, accept_mask=acc_b, amount=amount
        )

        rows.append(
            {
                "model": model,
                "window": window,
                "train_share_female": target_female,
                "window_share_female": p_f,
                "threshold_unweighted_50": base_t,
                "accept_unweighted": float(acc_b.mean()),
                "eod_abs_unweighted": abs(f_base.value),
                "util_mean_unweighted": float(
                    p_base.details.get("mean_utility_accepted", float("nan"))
                ),
                "threshold_reweight_gender_50": best_t,
                "accept_weighted": float(np.average(acc.astype(float), weights=weights)),
                "eod_abs_unweighted_at_reweight_t": abs(f_res.value),
                "eod_abs_weighted": abs(weighted_eod) if weighted_eod == weighted_eod else float("nan"),
                "util_mean_at_reweight_t": float(
                    p_res.details.get("mean_utility_accepted", float("nan"))
                ),
                "note": "Reweight matches train gender mix; metrics descriptive only.",
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    frontier_path = config.ANALYSIS_DIR / "frontiers_baseline.csv"
    if not frontier_path.exists():
        print(f"Missing {frontier_path}")
        return 1

    frontiers = pd.read_csv(frontier_path)
    # drop genderfeat from primary matched slice summary clarity — keep all in detail
    detail, reps = matched_accept_slice(frontiers)
    detail.to_csv(config.ANALYSIS_DIR / "matched_accept_slice_detail.csv", index=False)
    reps.to_csv(config.ANALYSIS_DIR / "matched_accept_slice.csv", index=False)

    # compact thesis view: xgboost + logistic closest_to_50pct
    compact = reps[
        (reps["role"] == "closest_to_50pct")
        & (reps["model"].isin(["xgboost", "logistic"]))
    ].sort_values(["model", "window"])
    compact.to_csv(config.ANALYSIS_DIR / "matched_accept_slice_compact.csv", index=False)

    # figure: |EOD| and util at ~50% accept
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for model in ("xgboost", "logistic"):
        sub = compact[compact["model"] == model]
        if sub.empty:
            continue
        order = [w for w in WINDOWS if w in set(sub["window"])]
        x = np.arange(len(order))
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        eod = [float(sub.loc[sub["window"] == w, "fairness_abs_eod"].iloc[0]) for w in order]
        util = [float(sub.loc[sub["window"] == w, "profit_mean"].iloc[0]) for w in order]
        axes[0].bar(x, eod, color=["#4C78A8", "#F58518", "#54A24B"][: len(order)])
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(order)
        axes[0].set_ylabel("|EOD|")
        axes[0].set_title(f"{model}: |EOD| at ~50% accept")
        axes[1].bar(x, util, color=["#4C78A8", "#F58518", "#54A24B"][: len(order)])
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(order)
        axes[1].set_ylabel("Mean utility")
        axes[1].set_title(f"{model}: utility at ~50% accept")
        fig.tight_layout()
        path = fig_dir / f"matched_accept_50_{model}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"Wrote {path}")

    shift, hist_path = score_shift_stats("xgboost")
    shift.to_csv(config.ANALYSIS_DIR / "score_shift_summary.csv", index=False)
    print(f"Wrote {hist_path}")

    probe = mix_probe("xgboost")
    probe.to_csv(config.ANALYSIS_DIR / "mix_probe_gender_reweight.csv", index=False)

    write_json(
        config.ANALYSIS_DIR / "diagnostics_c6_c9_c10_meta.json",
        {
            "matched_accept_target": TARGET_ACCEPT,
            "matched_accept_band": BAND,
            "c9_note": (
                "Gender reweight matches train female share on OOT/COVID. "
                "Does not identify causal mix effects."
            ),
            "c10_note": "KS compares score CDFs to train; histograms are density overlays.",
        },
    )

    print("\nMatched accept (closest to 50%):")
    print(compact.to_string(index=False))
    print("\nMix probe:")
    print(probe.to_string(index=False))
    print("\nScore shift:")
    print(shift.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
