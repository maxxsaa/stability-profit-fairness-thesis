#!/usr/bin/env python3
"""Greyscale figures for the thesis, body (F1-F14) and appendix (A1-A9).

Reads tables already under outputs/analysis/ and writes PNGs to
outputs/analysis/figures/. Several filenames are shared with the colour plots
written by earlier scripts, so this must run last. The mapping from figures
and tables to the manuscript is in docs/OUTPUTS.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

ANALYSIS = config.ANALYSIS_DIR
FIG_DIR = ANALYSIS / "figures"

WINDOW_ORDER = ["train", "oot", "covid"]
WINDOW_LABELS = {"train": "Training", "oot": "Out of time", "covid": "COVID"}
WINDOW_COLORS = {"train": "#111111", "oot": "#666666", "covid": "#B0B0B0"}
WINDOW_MARKERS = {"train": "o", "oot": "s", "covid": "^"}
WINDOW_LINESTYLES = {"train": "-", "oot": "--", "covid": ":"}
MODEL_LABELS = {"logistic": "Logistic regression", "xgboost": "Gradient boosting"}
MODEL_COLORS = {"logistic": "#111111", "xgboost": "#8A8A8A"}
MEN_COLOR = "#444444"
WOMEN_COLOR = "#B8B8B8"
POLICY_ORDER = ["train_only", "train_plus_oot", "oot_only"]
POLICY_LABELS = {
    "train_only": "Frozen\n(training only)",
    "train_plus_oot": "Training +\nout of time",
    "oot_only": "Out of time\nonly",
}
POLICY_COLORS = ["#111111", "#666666", "#B0B0B0"]
AGE_BANDS = ["under_25", "25_34", "35_44", "45_54", "55_plus"]
AGE_LABELS = ["Under 25", "25–34", "35–44", "45–54", "55+"]
PROFIT_LABEL = "Expected profit per kept loan (EUR)"
GAP_LABEL = "Gender gap among repaying borrowers"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#888888",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 160,
    }
)


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


def _wlabels(windows: list[str]) -> list[str]:
    return [WINDOW_LABELS[w] for w in windows]


def _label_bars(ax: plt.Axes, bars, fmt: str = "{:.0f}") -> None:
    for bar in bars:
        h = bar.get_height()
        if np.isnan(h):
            continue
        if fmt.format(abs(h)) == fmt.format(0):
            h = 0.0
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 2 if h >= 0 else -2),
            textcoords="offset points",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
        )
    if any(b.get_height() < 0 for b in bars):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.08 * (hi - lo), hi)


def _grouped_bars(ax, groups, series, values, colors, labels, width=0.25, fmt=None):
    x = np.arange(len(groups))
    n = len(series)
    for i, s in enumerate(series):
        bars = ax.bar(
            x + (i - (n - 1) / 2) * width,
            values[s],
            width,
            label=labels[s],
            color=colors[s],
            edgecolor="black",
            linewidth=0.4,
        )
        if fmt:
            _label_bars(ax, bars, fmt)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)


def _frontier(model: str, name: str) -> None:
    df = pd.read_csv(ANALYSIS / "frontiers_baseline.csv")
    sub = df[df["model"] == model]
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for w in WINDOW_ORDER:
        g = sub[sub["window"] == w].sort_values("threshold")
        if g.empty:
            continue
        ax.plot(
            g["fairness__equal_opportunity"],
            g["profit_mean"],
            marker=WINDOW_MARKERS[w],
            linestyle=WINDOW_LINESTYLES[w],
            color=WINDOW_COLORS[w],
            label=WINDOW_LABELS[w],
            linewidth=1.5,
            markersize=3,
        )
        half = g.iloc[(g["accept_rate"] - 0.5).abs().argmin()]
        ax.plot(
            half["fairness__equal_opportunity"],
            half["profit_mean"],
            marker=WINDOW_MARKERS[w],
            markersize=11,
            markerfacecolor="white",
            markeredgecolor=WINDOW_COLORS[w] if w != "covid" else "#777777",
            markeredgewidth=1.8,
            linestyle="none",
        )
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.plot([], [], marker="o", markersize=9, markerfacecolor="white", markeredgecolor="#333333",
            linestyle="none", label="Half of the loans kept")
    ylo, yhi = ax.get_ylim()
    xlo, xhi = ax.get_xlim()
    ax.text(xlo + 0.01 * (xhi - xlo), yhi, "Women kept less", ha="left", va="top", fontsize=9)
    ax.text(xhi - 0.01 * (xhi - xlo), yhi, "Women kept more", ha="right", va="top", fontsize=9)
    ax.set_xlabel(f"{GAP_LABEL} (share of women kept minus share of men kept)")
    ax.set_ylabel(PROFIT_LABEL)
    ax.set_title(f"{MODEL_LABELS[model]}: gender gap and profit as the cutoff moves")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    _save(fig, name)


def f1_frontier() -> None:
    _frontier("xgboost", "frontier_xgboost.png")


def f2_auc() -> None:
    df = pd.read_csv(ANALYSIS / "frontiers_baseline.csv")
    auc = (
        df.groupby(["model", "window"], as_index=False)["auc"]
        .first()
        .pivot(index="window", columns="model", values="auc")
        .reindex(WINDOW_ORDER)
    )
    models = [m for m in ("logistic", "xgboost") if m in auc.columns]
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    _grouped_bars(
        ax,
        _wlabels(WINDOW_ORDER),
        models,
        {m: auc[m].to_numpy() for m in models},
        MODEL_COLORS,
        MODEL_LABELS,
        width=0.36,
        fmt="{:.3f}",
    )
    hold = ANALYSIS / "train_holdout_check.csv"
    if hold.exists():
        h = pd.read_csv(hold)
        for i, m in enumerate(models):
            row = h[(h["model"] == m) & (h["scores"] == "out_of_fold")]
            if row.empty:
                continue
            ax.plot(
                0 + (i - (len(models) - 1) / 2) * 0.36,
                float(row["auc"].iloc[0]),
                marker="_",
                markersize=22,
                markeredgewidth=2.2,
                color="white" if m == "logistic" else "black",
                linestyle="none",
                label="Training, scored on held-out folds" if m == "xgboost" else None,
            )
    ax.set_ylabel("AUC (0.5 = random ranking)")
    ax.set_ylim(0.5, 0.85)
    ax.set_title("How well the score ranks defaulters above repayers")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, "auc_by_window.png")


def f3_cost_of_fairness() -> None:
    cof = pd.read_csv(ANALYSIS / "cost_of_fairness.csv")
    bx = cof[
        (cof["model"] == "xgboost")
        & (cof["min_accept_rate"] == 0.5)
        & (cof["scenario"] == "baseline")
    ].drop_duplicates(subset=["window", "target_fairness_abs"])
    cols = [c for c in WINDOW_ORDER if c in set(bx["window"])]
    levels = bx.pivot_table(
        index="target_fairness_abs", columns="window", values="profit_mean", aggfunc="first"
    )[cols]
    delta = bx.pivot_table(
        index="target_fairness_abs", columns="window", values="cost_of_fairness_mean", aggfunc="first"
    )[cols]
    groups = [f"gap ≤ {t:.2f}" for t in levels.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    panels = (
        (levels, "Profit at the best cutoff that meets the target", PROFIT_LABEL),
        (delta, "Profit given up to meet the target", "Cost of fairness (EUR per kept loan)"),
    )
    for ax, (table, title, ylab) in zip(axes, panels):
        _grouped_bars(
            ax,
            groups,
            cols,
            {c: table[c].to_numpy() for c in cols},
            WINDOW_COLORS,
            WINDOW_LABELS,
            fmt="{:.0f}",
        )
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Target for the gender gap (absolute value)")
        ax.axhline(0, color="black", lw=0.8)
        ax.legend(frameon=False, fontsize=8)
    _save(fig, "cost_of_fairness_xgboost_acc50.png")


def f4_composition_mix() -> None:
    comp = pd.read_csv(ANALYSIS / "composition_by_window.csv").set_index("window")
    windows = [w for w in WINDOW_ORDER if w in comp.index]
    x = np.arange(len(windows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    bars = axes[0].bar(
        x, comp.loc[windows, "default_rate"], color=[WINDOW_COLORS[w] for w in windows],
        edgecolor="black", linewidth=0.4,
    )
    _label_bars(axes[0], bars, "{:.2f}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(_wlabels(windows))
    axes[0].set_ylabel("Share of loans in default within 12 months")
    axes[0].set_title("Default rate")
    undefined = comp.loc[windows, "share_gender_undefined"].to_numpy()
    shares = {
        "male": comp.loc[windows, "share_male"].to_numpy() * (1 - undefined),
        "female": comp.loc[windows, "share_female"].to_numpy() * (1 - undefined),
        "undefined": undefined,
    }
    _grouped_bars(
        axes[1],
        _wlabels(windows),
        ["male", "female", "undefined"],
        shares,
        {"male": MEN_COLOR, "female": WOMEN_COLOR, "undefined": "white"},
        {"male": "Recorded as a man", "female": "Recorded as a woman", "undefined": "Not recorded"},
        width=0.26,
        fmt="{:.2f}",
    )
    axes[1].set_ylabel("Share of all loans")
    axes[1].set_title("Gender as recorded by Bondora")
    axes[1].set_ylim(0, 1)
    axes[1].legend(frameon=False)
    _save(fig, "composition_mix_by_window.png")


def f5_default_by_gender() -> None:
    comp = pd.read_csv(ANALYSIS / "composition_by_window.csv").set_index("window")
    windows = [w for w in WINDOW_ORDER if w in comp.index]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    cols = ["default_rate_male", "default_rate_female"]
    _grouped_bars(
        ax,
        _wlabels(windows),
        cols,
        {c: comp.loc[windows, c].to_numpy() for c in cols},
        {cols[0]: MEN_COLOR, cols[1]: WOMEN_COLOR},
        {cols[0]: "Men", cols[1]: "Women"},
        width=0.35,
        fmt="{:.2f}",
    )
    ax.set_ylabel("Share of loans in default within 12 months")
    ax.set_title("Default rate of men and of women")
    ax.legend(frameon=False)
    _save(fig, "composition_default_by_gender.png")


def f6_calibration() -> None:
    cal = pd.read_csv(ANALYSIS / "calibration_by_window.csv")
    sub = cal[cal["model"] == "xgboost"].set_index("window")
    windows = [w for w in WINDOW_ORDER if w in sub.index]
    x = np.arange(len(windows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(x, sub.loc[windows, "mean_score"], "o-", color="#111111", label="Average predicted probability")
    axes[0].plot(x, sub.loc[windows, "mean_y"], "s--", color="#888888", label="Observed default rate")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(_wlabels(windows))
    axes[0].set_ylabel("Probability of default")
    axes[0].set_title("Predicted against observed default")
    axes[0].legend(frameon=False)
    bars = axes[1].bar(
        x, sub.loc[windows, "calibration_gap_mean"], color=[WINDOW_COLORS[w] for w in windows],
        edgecolor="black", linewidth=0.4,
    )
    _label_bars(axes[1], bars, "{:.3f}")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(_wlabels(windows))
    axes[1].set_ylabel("Predicted minus observed")
    axes[1].set_title("Over-prediction of default")
    _save(fig, "calibration_gap_xgboost.png")


def f7_score_shift() -> None:
    import pyarrow.parquet as pq

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for w in WINDOW_ORDER:
        path = ANALYSIS / "scores" / f"xgboost__{w}.parquet"
        scores = pq.read_table(path, columns=["y_score"]).column("y_score").to_numpy()
        ax.hist(
            scores,
            bins=40,
            density=True,
            histtype="step",
            linewidth=1.8,
            label=WINDOW_LABELS[w],
            color=WINDOW_COLORS[w],
            linestyle=WINDOW_LINESTYLES[w],
        )
    ax.set_xlabel("Predicted probability of default")
    ax.set_ylabel("Density (area under each line = 1)")
    ax.set_title("Gradient boosting: how the scores are spread in each window")
    ax.legend(frameon=False)
    _save(fig, "score_shift_hist_xgboost.png")


def _adaptation(model: str, name: str) -> None:
    raw = json.loads((ANALYSIS / "adaptation_summary.json").read_text())
    rows = raw if isinstance(raw, list) else raw.get("rows", [])
    sub = pd.DataFrame(rows)
    sub = sub[sub["model"] == model].set_index("train_policy").reindex(POLICY_ORDER)
    labels = [POLICY_LABELS[p] for p in POLICY_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    panels = (
        ("auc", "Ranking (AUC)", "AUC", "{:.3f}", (0.5, 0.8)),
        ("mid_fairness_abs", "Gender gap, half of the loans kept", "Absolute gender gap", "{:.3f}", None),
        ("mid_profit_mean", "Profit, half of the loans kept", PROFIT_LABEL, "{:.0f}", None),
    )
    for ax, (col, title, ylab, fmt, ylim) in zip(axes, panels):
        bars = ax.bar(labels, sub[col], color=POLICY_COLORS, edgecolor="black", linewidth=0.4)
        _label_bars(ax, bars, fmt)
        ax.axhline(0, color="black", linewidth=0.8)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_ylabel(ylab)
    fig.suptitle(f"{MODEL_LABELS[model]}: three training sets, all scored on the COVID loans", fontsize=11)
    _save(fig, name)


def f8_adaptation() -> None:
    _adaptation("xgboost", "adaptation_xgboost.png")


def f9_cluster_contrasts() -> None:
    df = pd.read_csv(ANALYSIS / "cluster_bootstrap_contrasts.csv")
    blocks = (
        (
            "xgboost",
            (
                ("oot_minus_train", "Out of time minus training"),
                ("covid_minus_train", "COVID minus training"),
                ("covid_minus_oot", "COVID minus out of time"),
            ),
            "Same model, later window",
        ),
        (
            "xgboost_adaptation",
            (
                ("train_plus_oot_minus_train_only", "Training + out of time\nminus frozen"),
                ("oot_only_minus_train_only", "Out of time only\nminus frozen"),
            ),
            "Retrained model, COVID loans",
        ),
    )
    metrics = (
        ("auc", "AUC"),
        ("mid_eod_abs", "Absolute gender gap,\nhalf of the loans kept"),
        ("cof_0.05_acc50_cost", "Cost of a gap ≤ 0.05\n(EUR per kept loan)"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.8), gridspec_kw={"height_ratios": [3, 2]})
    for row, (group, contrasts, row_title) in enumerate(blocks):
        sub = df[df["group"] == group]
        for col, (metric, metric_title) in enumerate(metrics):
            ax = axes[row, col]
            for y, (key, _label) in enumerate(contrasts):
                hit = sub[(sub["metric"] == metric) & (sub["contrast"] == key)]
                if hit.empty:
                    continue
                r = hit.iloc[0]
                point, low, high = float(r["point"]), float(r["ci_low"]), float(r["ci_high"])
                excludes = bool(r["ci_excludes_zero"])
                ax.errorbar(
                    point,
                    y,
                    xerr=[[point - low], [high - point]],
                    fmt="o",
                    color="#111111",
                    ecolor="#444444",
                    elinewidth=1.2,
                    capsize=3,
                    markersize=6,
                    markerfacecolor="#111111" if excludes else "white",
                    markeredgecolor="#111111",
                )
            ax.axvline(0, color="#888888", linewidth=0.9)
            ax.set_yticks(np.arange(len(contrasts)))
            ax.set_yticklabels([label for _key, label in contrasts] if col == 0 else [])
            ax.set_ylim(len(contrasts) - 0.5, -0.5)
            if row == 0:
                ax.set_title(metric_title)
            if col == 0:
                ax.set_ylabel(row_title)
            ax.set_xlabel("Change (dot) and 95% interval (line)")
    fig.suptitle(
        "Gradient boosting: changes between windows. Filled dot: the interval excludes zero.",
        fontsize=11,
    )
    _save(fig, "cluster_contrasts_xgboost.png")


def f10_age() -> None:
    df = pd.read_csv(ANALYSIS / "age_eo_acc50.csv")
    sub = df[df["model"] == "xgboost"]
    bands = [b for b in AGE_BANDS if b in set(sub["band"])]
    windows = [w for w in WINDOW_ORDER if w in set(sub["window"])]
    values = {
        w: [
            float(sub.loc[(sub["window"] == w) & (sub["band"] == b), "accept_rate_among_goods"].iloc[0])
            for b in bands
        ]
        for w in windows
    }
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    _grouped_bars(
        ax, [AGE_LABELS[AGE_BANDS.index(b)] for b in bands], windows, values, WINDOW_COLORS, WINDOW_LABELS,
        width=0.26,
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of repaying borrowers kept")
    ax.set_xlabel("Age band")
    ax.set_title("Gradient boosting: repaying borrowers kept, by age, half of the loans kept")
    ax.legend(frameon=False)
    _save(fig, "age_eo_xgboost.png")


def a1_frontier_logistic() -> None:
    _frontier("logistic", "frontier_logistic.png")


def a2_cost_floors() -> None:
    cof = pd.read_csv(ANALYSIS / "cost_of_fairness.csv")
    sub = cof[
        (cof["model"] == "xgboost")
        & (cof["scenario"] == "baseline")
        & (cof["target_fairness_abs"] == 0.02)
        & (cof["min_accept_rate"].isin([0.5, 0.7]))
    ].drop_duplicates(subset=["window", "min_accept_rate"])
    piv = sub.pivot_table(index="window", columns="min_accept_rate", values="cost_of_fairness_mean").reindex(
        WINDOW_ORDER
    )
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    _grouped_bars(
        ax,
        _wlabels(WINDOW_ORDER),
        [0.5, 0.7],
        {k: piv[k].to_numpy() for k in (0.5, 0.7)},
        {0.5: "#111111", 0.7: "#B0B0B0"},
        {0.5: "Keep at least 50%", 0.7: "Keep at least 70%"},
        width=0.35,
        fmt="{:.0f}",
    )
    ax.set_ylabel("Cost of fairness (EUR per kept loan)")
    ax.set_title("Gradient boosting: cost of a gender gap ≤ 0.02, two keep floors")
    ax.legend(frameon=False)
    _save(fig, "cost_of_fairness_xgboost_acc50_vs_acc70.png")


def a3_cost_adaptation() -> None:
    d = pd.read_csv(ANALYSIS / "cost_of_fairness_adapt_delta_xgboost_acc50.csv").set_index("target_fairness_abs")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _grouped_bars(
        ax,
        [f"gap ≤ {t:.2f}" for t in d.index],
        POLICY_ORDER,
        {p: d[p].to_numpy() for p in POLICY_ORDER},
        dict(zip(POLICY_ORDER, POLICY_COLORS)),
        {p: POLICY_LABELS[p].replace("\n", " ") for p in POLICY_ORDER},
        fmt="{:.0f}",
    )
    ax.set_ylabel("Cost of fairness (EUR per kept loan)")
    ax.set_xlabel("Target for the gender gap (absolute value)")
    ax.set_title("Gradient boosting on COVID loans: cost of fairness by training set")
    ax.legend(frameon=False)
    _save(fig, "cost_of_fairness_adapt_xgboost_acc50.png")


def a4_margin() -> None:
    s = pd.read_csv(ANALYSIS / "utility_sensitivity.csv")
    sub = s[(s["model"] == "xgboost") & (np.isclose(s["lgd"], config.UTILITY_LGD))]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for w in WINDOW_ORDER:
        g = sub[sub["window"] == w].sort_values("margin_rate")
        ax.plot(
            g["margin_rate"] * 100,
            g["mid_profit_mean"],
            marker=WINDOW_MARKERS[w],
            linestyle=WINDOW_LINESTYLES[w],
            color=WINDOW_COLORS[w],
            label=WINDOW_LABELS[w],
            linewidth=1.6,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(config.UTILITY_MARGIN_RATE * 100, color="#888888", linewidth=0.9, linestyle="--")
    ax.text(config.UTILITY_MARGIN_RATE * 100, ax.get_ylim()[1], " main choice", va="top", fontsize=8)
    ax.set_xlabel("Margin earned on a repaid loan (% of the amount)")
    ax.set_ylabel(PROFIT_LABEL)
    ax.set_title("Gradient boosting: profit with half of the loans kept, other margins")
    ax.legend(frameon=False)
    _save(fig, "sensitivity_margin_xgboost.png")


def a5_matched_band() -> None:
    d = pd.read_csv(ANALYSIS / "matched_accept_slice_detail.csv")
    sub = d[(d["model"] == "xgboost") & d["in_band"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for w in WINDOW_ORDER:
        g = sub[sub["window"] == w].sort_values("accept_rate")
        for ax, col in zip(axes, ("fairness_abs_eod", "profit_mean")):
            ax.plot(
                g["accept_rate"],
                g[col],
                marker=WINDOW_MARKERS[w],
                linestyle=WINDOW_LINESTYLES[w],
                color=WINDOW_COLORS[w],
                label=WINDOW_LABELS[w],
            )
    axes[0].set_ylabel("Absolute gender gap")
    axes[0].set_title("Gender gap near half of the loans kept")
    axes[1].set_ylabel(PROFIT_LABEL)
    axes[1].set_title("Profit near half of the loans kept")
    for ax in axes:
        ax.set_xlabel("Share of loans kept")
        ax.legend(frameon=False, fontsize=8)
    _save(fig, "matched_accept_50_xgboost.png")


def a6_calibration_gender() -> None:
    cal = pd.read_csv(ANALYSIS / "calibration_by_window.csv")
    sub = cal[cal["model"] == "xgboost"].set_index("window")
    windows = [w for w in WINDOW_ORDER if w in sub.index]
    cols = ["calibration_gap_male", "calibration_gap_female"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    _grouped_bars(
        ax,
        _wlabels(windows),
        cols,
        {c: sub.loc[windows, c].to_numpy() for c in cols},
        {cols[0]: MEN_COLOR, cols[1]: WOMEN_COLOR},
        {cols[0]: "Men", cols[1]: "Women"},
        width=0.35,
        fmt="{:.3f}",
    )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Predicted minus observed default rate")
    ax.set_title("Gradient boosting: over-prediction of default, by gender")
    ax.legend(frameon=False)
    _save(fig, "calibration_gap_by_gender_xgboost.png")


def a7_country() -> None:
    comp = pd.read_csv(ANALYSIS / "composition_by_window.csv").set_index("window")
    windows = [w for w in WINDOW_ORDER if w in comp.index]
    names = {"EE": "Estonia", "FI": "Finland", "ES": "Spain"}
    shades = {"EE": "#222222", "FI": "#777777", "ES": "#C8C8C8"}
    x = np.arange(len(windows))
    bottom = np.zeros(len(windows))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for c in ("EE", "FI", "ES"):
        col = f"share_country_{c}"
        if col not in comp.columns:
            continue
        vals = comp.loc[windows, col].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=names[c], color=shades[c], edgecolor="black", linewidth=0.4)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(_wlabels(windows))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of loans")
    ax.set_title("Country of the borrower")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _save(fig, "composition_country_mix.png")


def _interval_rows(ax, rows, xlabel: str) -> None:
    """Horizontal point-and-interval chart; rows are (label, point, low, high)."""
    for y, (_label, point, low, high) in enumerate(rows):
        excludes = low > 0 or high < 0
        ax.errorbar(
            point, y, xerr=[[point - low], [high - point]], fmt="o", color="#111111",
            ecolor="#444444", elinewidth=1.2, capsize=3, markersize=6,
            markerfacecolor="#111111" if excludes else "white", markeredgecolor="#111111",
        )
    ax.axvline(0, color="#888888", linewidth=0.9)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(xlabel)


def f11_country_keep() -> None:
    op = pd.read_csv(ANALYSIS / "country_operating_point.csv")
    sub = op[op["model"] == "xgboost"]
    names = {"EE": "Estonia", "FI": "Finland", "ES": "Spain"}
    shades = {"EE": "#222222", "FI": "#777777", "ES": "#C8C8C8"}
    countries = list(names)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax, col, title in (
        (axes[0], "keep_rate_repayers", "Repaying borrowers kept"),
        (axes[1], "share_of_kept", "Share of the kept loans"),
    ):
        values = {
            c: np.array([float(sub.loc[(sub["window"] == w) & (sub["country"] == c), col].iloc[0]) for w in WINDOW_ORDER])
            for c in countries
        }
        _grouped_bars(ax, _wlabels(WINDOW_ORDER), countries, values, shades, names, width=0.26, fmt="{:.2f}")
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
    axes[0].set_ylabel("Share")
    axes[0].legend(frameon=False)
    fig.suptitle("Gradient boosting, half of the loans kept: who is kept, by country of residence", fontsize=11)
    _save(fig, "country_operating_point_xgboost.png")


def f12_gender_clean_regime() -> None:
    s = pd.read_csv(ANALYSIS / "gender_clean_regime_summary.csv")
    periods = (
        ("train", "Training (sparse)"),
        ("oot_sparse", "Out of time, to 3 Jul 2019 (sparse)"),
        ("oot_clean", "Out of time, from 4 Jul 2019 (clean)"),
        ("covid", "COVID (clean)"),
    )
    metrics = (("eo_signed", "Pooled"), ("eo_std_cc", "Same country × customer mix"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        rows = []
        for key, label in periods:
            r = s[(s["group"] == "xgboost") & (s["window"] == key) & (s["metric"] == metric)].iloc[0]
            rows.append((label, float(r["point"]), float(r["lo"]), float(r["hi"])))
        _interval_rows(ax, rows, "Women minus men, repaying borrowers kept")
        ax.set_title(title)
    fig.suptitle("Gradient boosting: gender gap by gender-recording period (filled dot: interval excludes zero)", fontsize=11)
    _save(fig, "gender_clean_regime_xgboost.png")


def f13_noisy_bounds() -> None:
    a = pd.read_csv(ANALYSIS / "gender_noisy_audit.csv")
    sub = a[(a["model"] == "xgboost") & (a["benchmark"] == "clean")].set_index("window")
    periods = (
        ("train", "Training"),
        ("oot_sparse", "Out of time,\nto 3 Jul 2019"),
        ("oot_clean", "Out of time,\nfrom 4 Jul 2019"),
        ("covid", "COVID"),
    )
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for y, (key, _label) in enumerate(periods):
        r = sub.loc[key]
        ax.plot([r["gap_lower"], r["gap_upper"]], [y, y], color="#888888", linewidth=6, solid_capstyle="butt")
        ax.plot(r["gap_recorded"], y, "o", color="#111111", markersize=7, label="As recorded" if y == 0 else None)
        ax.plot(r["gap_random"], y, "D", color="white", markeredgecolor="#111111", markersize=6,
                label="Random miscoding" if y == 0 else None)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(np.arange(len(periods)))
    ax.set_yticklabels([p[1] for p in periods])
    ax.set_ylim(len(periods) - 0.5, -0.5)
    ax.set_xlabel("Women minus men, repaying borrowers kept (grey bar: worst-case bounds)")
    ax.set_title("Gradient boosting: gender gap if part of the recorded men are women")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "gender_noisy_bounds_xgboost.png")


def f14_age_blind() -> None:
    s = pd.read_csv(ANALYSIS / "age_blind_summary.csv")
    sub = s[s["group"] == "xgboost"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
    for ax, (suffix, title) in zip(axes, (("eo_young", "All countries"), ("eo_young_within_ee", "Estonia only"))):
        values = {}
        for prefix in ("with_age", "no_age"):
            values[prefix] = np.array([
                float(sub[(sub["window"] == w) & (sub["metric"] == f"{prefix}_{suffix}")]["point"].iloc[0])
                for w in WINDOW_ORDER
            ])
        _grouped_bars(
            ax, _wlabels(WINDOW_ORDER), ["with_age", "no_age"], values,
            {"with_age": "#333333", "no_age": "#BBBBBB"},
            {"with_age": "Age is a model input", "no_age": "Model refitted without age"},
            width=0.35, fmt="{:.2f}",
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylim(-0.7, 0.32)
    axes[0].set_ylabel("Under 25 minus 25 and over,\nrepaying borrowers kept")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Gradient boosting, half of the loans kept: age gap with and without age as an input", fontsize=11)
    _save(fig, "age_blind_xgboost.png")


def a8_group_thresholds() -> None:
    d = pd.read_csv(ANALYSIS / "group_threshold_adaptation.csv")
    sub = d[(d["model"] == "xgboost") & (d["window"] == "covid") & (d["pick"] == "cof_target")]
    styles = {
        "shared_threshold": ("One cutoff for everyone", "#111111", "-", "o"),
        "group_thresholds": ("Separate cutoffs for men and women", "#888888", "--", "s"),
    }
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for policy, (label, color, ls, marker) in styles.items():
        g = sub[sub["policy"] == policy].sort_values("target_eod_abs")
        ax.plot(g["target_eod_abs"], g["cost_of_fairness_mean"], marker=marker, linestyle=ls, color=color, label=label)
    ax.set_xlabel("Target for the gender gap (absolute value)")
    ax.set_ylabel("Cost of fairness (EUR per kept loan)")
    ax.set_title("Gradient boosting, COVID loans, keep at least 50%")
    ax.legend(frameon=False)
    _save(fig, "group_threshold_cof_xgboost_covid.png")


def a9_adaptation_logistic() -> None:
    _adaptation("logistic", "adaptation_logistic.png")


REGIME_PERIODS = (
    ("train", None, "Training (sparse)", "#111111", "-", "o"),
    ("oot", False, "Out of time, to 3 Jul 2019 (sparse)", "#555555", "--", "s"),
    ("oot", True, "Out of time, from 4 Jul 2019 (clean)", "#888888", "-.", "D"),
    ("covid", None, "COVID (clean)", "#B0B0B0", ":", "^"),
)


def f15_frontier_by_regime() -> None:
    from src.evaluation.group_gaps import GRID, keep_matrix, loan_utility
    from src.evaluation.score_frames import load_window

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for window, clean, label, color, ls, marker in REGIME_PERIODS:
        df = load_window("xgboost", window)
        if clean is not None:
            df = df[df["clean"] == clean]
        y = df["y"].to_numpy()
        p = df["p"].to_numpy()
        keep = keep_matrix(p).astype(float)
        good = y == 0
        f, m = df["female"].to_numpy(), df["male"].to_numpy()
        gap = keep[good & f].mean(0) - keep[good & m].mean(0)
        n_kept = keep.sum(0)
        u = loan_utility(p, df["amount"].to_numpy())
        profit = np.divide((keep * u[:, None]).sum(0), n_kept, out=np.full(len(GRID), np.nan), where=n_kept > 0)
        ok = n_kept >= 50
        ax.plot(gap[ok], profit[ok], linestyle=ls, color=color, marker=marker, markevery=6,
                markersize=3, linewidth=1.5, label=label)
        half = int(np.argmin(np.abs(keep.mean(0) - 0.5)))
        ax.plot(gap[half], profit[half], marker=marker, markersize=11, markerfacecolor="white",
                markeredgecolor=color if color != "#B0B0B0" else "#777777", markeredgewidth=1.8, linestyle="none")
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.plot([], [], marker="o", markersize=9, markerfacecolor="white", markeredgecolor="#333333",
            linestyle="none", label="Half of the loans kept")
    ylo, yhi = ax.get_ylim()
    xlo, xhi = ax.get_xlim()
    ax.text(xlo + 0.01 * (xhi - xlo), yhi, "Women kept less", ha="left", va="top", fontsize=9)
    ax.text(xhi - 0.01 * (xhi - xlo), yhi, "Women kept more", ha="right", va="top", fontsize=9)
    ax.set_xlabel(f"{GAP_LABEL} (share of women kept minus share of men kept)")
    ax.set_ylabel(PROFIT_LABEL)
    ax.set_title("Gradient boosting: gender gap and profit by gender-recording period")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    _save(fig, "frontier_by_regime_xgboost.png")


def f16_why_estonia() -> None:
    strata = pd.read_csv(ANALYSIS / "country_default_strata.csv")
    blind = pd.read_csv(ANALYSIS / "country_blind_summary.csv")
    names = {"EE": "Estonia", "FI": "Finland", "ES": "Spain"}
    shades = {"EE": "#222222", "FI": "#777777", "ES": "#C8C8C8"}
    cells = (
        ("customer", "new", "New\ncustomers"),
        ("customer", "returning", "Returning\ncustomers"),
        ("verification", "not_verified", "Income not\nverified"),
        ("verification", "verified", "Income and\nexpenses verified"),
    )
    tr = strata[strata["window"] == "train"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    values = {
        c: np.array([
            float(tr[(tr["country"] == c) & (tr["stratum"] == s) & (tr["level"] == lvl)]["default_rate"].iloc[0])
            for s, lvl, _ in cells
        ])
        for c in names
    }
    _grouped_bars(axes[0], [c[2] for c in cells], list(names), values, shades, names, width=0.26, fmt="{:.2f}")
    axes[0].set_ylim(0, 0.8)
    axes[0].set_ylabel("Default rate within 12 months")
    axes[0].set_title("Training loans: default rate by country, within groups")
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    sub = blind[blind["group"] == "xgboost"]
    vals = {
        k: np.array([
            float(sub[(sub["window"] == w) & (sub["metric"] == f"{k}_share_ee_kept")]["point"].iloc[0])
            for w in WINDOW_ORDER
        ])
        for k in ("with_country", "no_country")
    }
    _grouped_bars(
        axes[1], _wlabels(WINDOW_ORDER), ["with_country", "no_country"], vals,
        {"with_country": "#333333", "no_country": "#BBBBBB"},
        {"with_country": "Country is an input", "no_country": "Refitted without country"},
        width=0.35, fmt="{:.2f}",
    )
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Estonian share of kept loans")
    axes[1].set_title("Half of the loans kept")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.5)
    axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _save(fig, "why_estonia_xgboost.png")


def f17_loans_per_borrower() -> None:
    d = pd.read_csv(ANALYSIS / "loans_per_borrower.csv")
    bins = ["1", "2", "3", "4", "5+"]
    values = {
        w: np.array([float(d[(d["window"] == w) & (d["loans"] == b)]["share_borrowers"].iloc[0]) for b in bins])
        for w in WINDOW_ORDER
    }
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    _grouped_bars(ax, bins, WINDOW_ORDER, values, WINDOW_COLORS, WINDOW_LABELS, width=0.26, fmt="{:.2f}")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Number of loans held by the borrower in the window")
    ax.set_ylabel("Share of borrowers")
    ax.legend(frameon=False)
    _save(fig, "loans_per_borrower.png")


def main() -> int:
    missing = [
        name
        for name in (
            "frontiers_baseline.csv",
            "cost_of_fairness.csv",
            "cost_of_fairness_adapt_delta_xgboost_acc50.csv",
            "composition_by_window.csv",
            "calibration_by_window.csv",
            "adaptation_summary.json",
            "cluster_bootstrap_contrasts.csv",
            "age_eo_acc50.csv",
            "utility_sensitivity.csv",
            "matched_accept_slice_detail.csv",
            "group_threshold_adaptation.csv",
        )
        if not (ANALYSIS / name).exists()
    ]
    score = ANALYSIS / "scores" / "xgboost__train.parquet"
    if not score.exists():
        missing.append("scores/xgboost__train.parquet")
    if missing:
        print("Missing: " + ", ".join(missing))
        return 1
    for fn in (
        f1_frontier,
        f2_auc,
        f3_cost_of_fairness,
        f4_composition_mix,
        f5_default_by_gender,
        f6_calibration,
        f7_score_shift,
        f8_adaptation,
        f9_cluster_contrasts,
        f10_age,
        f11_country_keep,
        f12_gender_clean_regime,
        f13_noisy_bounds,
        f14_age_blind,
        a1_frontier_logistic,
        a2_cost_floors,
        a3_cost_adaptation,
        a4_margin,
        a5_matched_band,
        a6_calibration_gender,
        a7_country,
        a8_group_thresholds,
        a9_adaptation_logistic,
        f15_frontier_by_regime,
        f16_why_estonia,
        f17_loans_per_borrower,
    ):
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
