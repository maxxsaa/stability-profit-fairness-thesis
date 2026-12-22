#!/usr/bin/env python3
"""Cost-of-fairness tables at fixed |EOD| targets (with optional volume floors)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.cost_of_fairness import (  # noqa: E402
    frontier_from_scores_frame,
    select_at_fairness_target,
)
from src.evaluation.report import write_json  # noqa: E402
from src.io_artifacts import list_score_keys, load_scores  # noqa: E402


def _collect(model: str, window: str, scenario: str, scores: pd.DataFrame) -> list[dict]:
    frontier = frontier_from_scores_frame(scores)
    rows = []
    for min_acc in config.COST_OF_FAIRNESS_MIN_ACCEPT_RATES:
        for target in config.FAIRNESS_ABS_TARGETS:
            sel = select_at_fairness_target(
                frontier,
                target,
                min_accept_rate=min_acc,
            )
            rows.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "window": window,
                    "n": len(scores),
                    "volume_floor": "none" if min_acc is None else f"accept>={min_acc:.2f}",
                    **sel,
                }
            )
    return rows


def main() -> int:
    keys = list_score_keys()
    if not keys:
        print("No scores found. Run baseline (+ adaptation) first.")
        return 1

    rows: list[dict] = []
    main_models = set(config.CLUSTER_BOOTSTRAP_MODELS)
    baseline_keys = [(m, w) for m, w in keys if m in main_models]
    adapt_keys = [(m, w) for m, w in keys if "__adapt_" in m and m.split("__")[0] in main_models]

    print("=== Baseline ===")
    for model, window in baseline_keys:
        scores = load_scores(model, window)
        part = _collect(model, window, "baseline", scores)
        rows.extend(part)
        # print volume floor 0.50 only (most interpretable)
        for r in part:
            if r["volume_floor"] != "accept>=0.50":
                continue
            flag = "" if r["feasible"] else " [infeasible]"
            print(
                f"  {model:8s} {window:5s} |EOD|≤{r['target_fairness_abs']:.2f} "
                f"@acc≥0.5: u={r['profit_mean']:.1f}  cost={r['cost_of_fairness_mean']:.1f}  "
                f"({r.get('cost_of_fairness_pct_abs_best', float('nan')):.0f}% |best|)  "
                f"|EOD|={r['fairness_abs']:.3f}  acc={r['accept_rate']:.2f}"
                f"  def={r.get('accepted_default_rate', float('nan')):.3f}{flag}"
            )

    print("\n=== Adaptation (COVID) ===")
    for model_tag, window in adapt_keys:
        model, policy = model_tag.split("__adapt_", 1)
        scores = load_scores(model_tag, window)
        part = _collect(model, window, f"adapt:{policy}", scores)
        for r in part:
            r["train_policy"] = policy
        rows.extend(part)
        for r in part:
            if r["volume_floor"] != "accept>=0.50":
                continue
            print(
                f"  {model:8s} {policy:16s} |EOD|≤{r['target_fairness_abs']:.2f} "
                f"@acc≥0.5: u={r['profit_mean']:.1f}  cost={r['cost_of_fairness_mean']:.1f}  "
                f"|EOD|={r['fairness_abs']:.3f}"
            )

    table = pd.DataFrame(rows)
    out_csv = config.ANALYSIS_DIR / "cost_of_fairness.csv"
    table.to_csv(out_csv, index=False)

    # Refresh baseline frontiers from saved scores without refitting models
    frontier_parts = []
    for model, window in baseline_keys:
        scores = load_scores(model, window)
        fr = frontier_from_scores_frame(scores)
        fr.insert(0, "window", window)
        fr.insert(0, "model", model)
        fr.insert(2, "n_window", len(scores))
        frontier_parts.append(fr)
    if frontier_parts:
        from src.evaluation.report import frontier_window_summary

        frontiers = pd.concat(frontier_parts, ignore_index=True)
        frontiers_path = config.ANALYSIS_DIR / "frontiers_baseline.csv"
        frontiers.to_csv(frontiers_path, index=False)
        summary_rows = frontier_window_summary(frontiers)
        for row in summary_rows:
            mask = (frontiers["model"] == row["model"]) & (frontiers["window"] == row["window"])
            row["n_window"] = int(frontiers.loc[mask, "n_window"].iloc[0])
        write_json(config.ANALYSIS_DIR / "frontier_window_summary.json", summary_rows)
        print(f"\nRefreshed {frontiers_path} (+ accepted_default_rate)")

    def _write_floor_tables(floor_label: str, suffix: str) -> pd.DataFrame:
        focus_f = table[table["volume_floor"] == floor_label].copy()
        base_f = focus_f[focus_f["scenario"] == "baseline"]
        for model in sorted(base_f["model"].unique()):
            sub = base_f[base_f["model"] == model]
            cols = [c for c in ["train", "oot", "covid"] if c in sub["window"].unique()]
            for value_col, name in (
                ("profit_mean", "levels"),
                ("cost_of_fairness_mean", "delta"),
                ("cost_of_fairness_pct_abs_best", "pct"),
                ("accepted_default_rate", "accepted_default"),
            ):
                if value_col not in sub.columns:
                    continue
                piv = sub.pivot_table(
                    index="target_fairness_abs",
                    columns="window",
                    values=value_col,
                    aggfunc="first",
                )
                piv = piv[[c for c in cols if c in piv.columns]]
                piv.to_csv(config.ANALYSIS_DIR / f"cost_of_fairness_{name}_{model}_{suffix}.csv")
        return focus_f

    # Focus thesis tables on volume floors 50% (primary) and 70% (robustness)
    focus = _write_floor_tables("accept>=0.50", "acc50")
    focus70 = _write_floor_tables("accept>=0.70", "acc70")
    base = focus[focus["scenario"] == "baseline"]
    base70 = focus70[focus70["scenario"] == "baseline"]

    for model in sorted(base["model"].unique()):
        sub = base[base["model"] == model]
        levels = pd.read_csv(config.ANALYSIS_DIR / f"cost_of_fairness_levels_{model}_acc50.csv", index_col=0)
        delta = pd.read_csv(config.ANALYSIS_DIR / f"cost_of_fairness_delta_{model}_acc50.csv", index_col=0)
        print(f"\n[{model}] mean utility @ acc≥0.5 & |EOD|≤target:")
        print(levels.round(2).to_string())
        print(f"[{model}] cost vs best util under same volume floor:")
        print(delta.round(2).to_string())
        pct_path = config.ANALYSIS_DIR / f"cost_of_fairness_pct_{model}_acc50.csv"
        if pct_path.exists():
            print(f"[{model}] cost as % of |best util| @ acc≥0.5:")
            print(pd.read_csv(pct_path, index_col=0).round(1).to_string())

    if len(base70):
        for model in sorted(base70["model"].unique()):
            pct70 = config.ANALYSIS_DIR / f"cost_of_fairness_pct_{model}_acc70.csv"
            delta70 = config.ANALYSIS_DIR / f"cost_of_fairness_delta_{model}_acc70.csv"
            if delta70.exists():
                print(f"\n[{model}] cost @ acc≥0.7:")
                print(pd.read_csv(delta70, index_col=0).round(2).to_string())
            if pct70.exists():
                print(f"[{model}] cost % |best| @ acc≥0.7:")
                print(pd.read_csv(pct70, index_col=0).round(1).to_string())

    adapt = focus[focus["scenario"].str.startswith("adapt:")].copy()
    for model in sorted(adapt["model"].unique()):
        sub = adapt[adapt["model"] == model]
        piv = sub.pivot_table(
            index="target_fairness_abs",
            columns="train_policy",
            values="profit_mean",
            aggfunc="first",
        )
        piv.to_csv(config.ANALYSIS_DIR / f"cost_of_fairness_adapt_levels_{model}_acc50.csv")
        cost = sub.pivot_table(
            index="target_fairness_abs",
            columns="train_policy",
            values="cost_of_fairness_mean",
            aggfunc="first",
        )
        cost.to_csv(config.ANALYSIS_DIR / f"cost_of_fairness_adapt_delta_{model}_acc50.csv")
        print(f"\n[{model} adaptation on COVID] mean utility @ acc≥0.5:")
        print(piv.round(2).to_string())
        print(f"[{model} adaptation] cost of fairness @ acc≥0.5:")
        print(cost.round(2).to_string())

    write_json(
        config.ANALYSIS_DIR / "cost_of_fairness_meta.json",
        {
            "fairness_metric": config.PRIMARY_FAIRNESS_METRIC,
            "targets": list(config.FAIRNESS_ABS_TARGETS),
            "volume_floors": [
                "none" if v is None else f"accept>={v:.2f}"
                for v in config.COST_OF_FAIRNESS_MIN_ACCEPT_RATES
            ],
            "primary_reporting_floor": "accept>=0.50",
            "robustness_floors": ["accept>=0.30", "accept>=0.70"],
            "definition": {
                "operating_point": (
                    "Max profit_mean among points with fairness_abs<=target "
                    "and accept_rate>=volume floor (if any)"
                ),
                "cost_of_fairness_mean": (
                    "best profit_mean under the same volume floor, minus the fair operating point"
                ),
                "cost_of_fairness_pct_abs_best": (
                    "100 * cost_of_fairness_mean / |best_profit_mean| "
                    "(scale-free companion when utilities are negative)"
                ),
                "accepted_default_rate": (
                    "Share of accepted loans that default within 12m (realised label)"
                ),
                "note": (
                    "Without a volume floor, utility-maximizing tips are often already very fair "
                    "(cost≈0). Volume floors make the trade-off visible at lender-relevant scale."
                ),
            },
        },
    )

    # Plots for xgboost @ acc>=0.5 (utility + cost + % cost)
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    bx = base[base["model"] == "xgboost"]
    if len(bx):
        levels = bx.pivot_table(
            index="target_fairness_abs", columns="window", values="profit_mean", aggfunc="first"
        )
        cols = [c for c in ["train", "oot", "covid"] if c in levels.columns]
        levels = levels[cols]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        x = np.arange(len(levels.index))
        width = 0.25
        for i, col in enumerate(levels.columns):
            axes[0].bar(x + i * width, levels[col].to_numpy(), width, label=col)
        axes[0].set_xticks(x + width)
        axes[0].set_xticklabels([f"≤{t:.2f}" for t in levels.index])
        axes[0].set_title("XGBoost utility @ acc≥0.5")
        axes[0].set_ylabel("Mean expected utility")
        axes[0].axhline(0, color="black", lw=0.8, alpha=0.5)
        axes[0].legend(title="window")
        axes[0].grid(True, axis="y", alpha=0.3)

        delta = bx.pivot_table(
            index="target_fairness_abs",
            columns="window",
            values="cost_of_fairness_mean",
            aggfunc="first",
        )[cols]
        for i, col in enumerate(delta.columns):
            axes[1].bar(x + i * width, delta[col].to_numpy(), width, label=col)
        axes[1].set_xticks(x + width)
        axes[1].set_xticklabels([f"≤{t:.2f}" for t in delta.index])
        axes[1].set_title("Cost of fairness @ acc≥0.5")
        axes[1].set_ylabel("Δ mean utility vs best under floor")
        axes[1].legend(title="window")
        axes[1].grid(True, axis="y", alpha=0.3)

        pct = bx.pivot_table(
            index="target_fairness_abs",
            columns="window",
            values="cost_of_fairness_pct_abs_best",
            aggfunc="first",
        )[cols]
        for i, col in enumerate(pct.columns):
            axes[2].bar(x + i * width, pct[col].to_numpy(), width, label=col)
        axes[2].set_xticks(x + width)
        axes[2].set_xticklabels([f"≤{t:.2f}" for t in pct.index])
        axes[2].set_title("Cost as % of |best util| @ acc≥0.5")
        axes[2].set_ylabel("% of |best mean utility|")
        axes[2].legend(title="window")
        axes[2].grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = fig_dir / "cost_of_fairness_xgboost_acc50.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"\nWrote {path}")

        # Companion figure: cost at 50% vs 70% for |EOD| <= 0.02
        compare_rows = table[
            (table["scenario"] == "baseline")
            & (table["model"] == "xgboost")
            & (table["target_fairness_abs"] == 0.02)
            & (table["volume_floor"].isin(["accept>=0.50", "accept>=0.70"]))
        ]
        if len(compare_rows):
            fig, ax = plt.subplots(figsize=(7, 4.2))
            windows = [w for w in ["train", "oot", "covid"] if w in compare_rows["window"].unique()]
            x = np.arange(len(windows))
            width = 0.35
            for i, floor in enumerate(["accept>=0.50", "accept>=0.70"]):
                vals = [
                    float(
                        compare_rows[
                            (compare_rows["window"] == w) & (compare_rows["volume_floor"] == floor)
                        ]["cost_of_fairness_mean"].iloc[0]
                    )
                    if len(
                        compare_rows[
                            (compare_rows["window"] == w) & (compare_rows["volume_floor"] == floor)
                        ]
                    )
                    else float("nan")
                    for w in windows
                ]
                ax.bar(x + i * width, vals, width, label=floor.replace("accept>=", "acc≥"))
            ax.set_xticks(x + width / 2)
            ax.set_xticklabels(windows)
            ax.set_ylabel("Cost of fairness (mean util)")
            ax.set_title("XGBoost cost @ |EOD|≤0.02 — floor 50% vs 70%")
            ax.legend()
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            path = fig_dir / "cost_of_fairness_xgboost_acc50_vs_acc70.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"Wrote {path}")

    axd = adapt[adapt["model"] == "xgboost"]
    if len(axd):
        piv = axd.pivot_table(
            index="target_fairness_abs",
            columns="train_policy",
            values="cost_of_fairness_mean",
            aggfunc="first",
        )
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(piv.index))
        width = 0.25
        for i, col in enumerate(piv.columns):
            ax.bar(x + i * width, piv[col].to_numpy(), width, label=col)
        ax.set_xticks(x + width * (len(piv.columns) - 1) / 2)
        ax.set_xticklabels([f"≤{t:.2f}" for t in piv.index])
        ax.set_xlabel("|EOD| target")
        ax.set_ylabel("Cost of fairness (mean util)")
        ax.set_title("Adaptation on COVID — cost of fairness @ acc≥0.5")
        ax.legend(title="train policy")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = fig_dir / "cost_of_fairness_adapt_xgboost_acc50.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Wrote {path}")

    print(f"Wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
