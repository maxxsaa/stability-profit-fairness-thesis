#!/usr/bin/env python3
"""Group-specific PD thresholds for equal opportunity on COVID scores.

Literature-style mitigation without Fairlearn: search (τ_male, τ_female) to
hit |EOD| targets under a volume floor, then compare to a single shared τ.

Primary eval window = COVID; models = logistic, xgboost (train_only scores).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.frontier import accept_mask_from_scores  # noqa: E402
from src.evaluation.report import write_json  # noqa: E402
from src.io_artifacts import load_scores  # noqa: E402
from src.metrics import get_fairness_metric, get_profit_metric  # noqa: E402

TARGETS = config.FAIRNESS_ABS_TARGETS
MIN_ACCEPT = 0.50
# slightly coarser grid for 2D search
THRESHOLDS = tuple(round(x, 2) for x in [i / 100 for i in range(5, 81, 5)])


def _eval_pair(
    y, p, sens, amount, t0: float, t1: float, fair, profit
) -> dict:
    # Loans without a recorded gender cannot receive a gender-specific cutoff;
    # they get the men's cutoff, which is the larger recorded group.
    acc = np.where(sens == 1, p < t1, p < t0)
    y_pred = acc.astype(int)
    f = fair.gap(y, y_pred, sens)
    pr = profit.portfolio_value(y_true=y, y_score=p, accept_mask=acc, amount=amount)
    return {
        "t_male": t0,
        "t_female": t1,
        "accept_rate": float(acc.mean()),
        "eod": float(f.value),
        "eod_abs": abs(float(f.value)),
        "profit_mean": float(pr.details.get("mean_utility_accepted", float("nan"))),
        "n_accepted": int(acc.sum()),
        "accepted_default_rate": float(y[acc].mean()) if acc.any() else float("nan"),
    }


def search_group_thresholds(model: str, window: str = "covid") -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = load_scores(model, window)
    y = sc["y_true"].to_numpy()
    p = sc["y_score"].to_numpy()
    sens = sc["sensitive"].to_numpy()
    amount = sc["amount"].to_numpy()
    fair = get_fairness_metric(config.PRIMARY_FAIRNESS_METRIC)
    profit = get_profit_metric(
        config.PRIMARY_PROFIT_METRIC,
        margin_rate=config.UTILITY_MARGIN_RATE,
        lgd=config.UTILITY_LGD,
    )

    # shared-threshold baseline points
    shared_rows = []
    for t in THRESHOLDS:
        r = _eval_pair(y, p, sens, amount, t, t, fair, profit)
        r["model"] = model
        r["window"] = window
        r["policy"] = "shared_threshold"
        shared_rows.append(r)
    shared = pd.DataFrame(shared_rows)

    # group-specific grid
    group_rows = []
    for t0, t1 in itertools.product(THRESHOLDS, THRESHOLDS):
        r = _eval_pair(y, p, sens, amount, t0, t1, fair, profit)
        r["model"] = model
        r["window"] = window
        r["policy"] = "group_thresholds"
        group_rows.append(r)
    group = pd.DataFrame(group_rows)

    # pick operating points
    picks = []
    for label, df in (("shared_threshold", shared), ("group_thresholds", group)):
        vol = df[df["accept_rate"] >= MIN_ACCEPT]
        if vol.empty:
            vol = df
        # unconstrained best util under volume
        best = vol.loc[vol["profit_mean"].idxmax()]
        picks.append(
            {
                **best.to_dict(),
                "pick": "best_util_vol",
                "target_eod_abs": None,
                "feasible": True,
            }
        )
        for tgt in TARGETS:
            feas = vol[vol["eod_abs"] <= tgt + 1e-12]
            if feas.empty:
                picks.append(
                    {
                        "model": model,
                        "window": window,
                        "policy": label,
                        "pick": "cof_target",
                        "target_eod_abs": tgt,
                        "feasible": False,
                        "t_male": float("nan"),
                        "t_female": float("nan"),
                        "accept_rate": float("nan"),
                        "eod_abs": float("nan"),
                        "profit_mean": float("nan"),
                        "cost_of_fairness_mean": float("nan"),
                    }
                )
                continue
            row = feas.loc[feas["profit_mean"].idxmax()]
            cost = float(best["profit_mean"] - row["profit_mean"])
            picks.append(
                {
                    **row.to_dict(),
                    "pick": "cof_target",
                    "target_eod_abs": tgt,
                    "feasible": True,
                    "best_util_vol": float(best["profit_mean"]),
                    "cost_of_fairness_mean": cost,
                    "cost_of_fairness_pct_abs_best": (
                        100.0 * cost / abs(float(best["profit_mean"]))
                        if float(best["profit_mean"]) != 0
                        else float("nan")
                    ),
                }
            )
    return pd.concat([shared, group], ignore_index=True), pd.DataFrame(picks)


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    all_grid = []
    all_picks = []
    for model in ("xgboost", "logistic"):
        try:
            grid, picks = search_group_thresholds(model, "covid")
        except FileNotFoundError as e:
            print(e)
            continue
        all_grid.append(grid)
        all_picks.append(picks)
        print(f"\n{model} COVID picks:")
        show = picks[picks["pick"].isin(["best_util_vol", "cof_target"])]
        cols = [
            c
            for c in (
                "policy",
                "pick",
                "target_eod_abs",
                "feasible",
                "t_male",
                "t_female",
                "accept_rate",
                "eod_abs",
                "profit_mean",
                "cost_of_fairness_mean",
                "cost_of_fairness_pct_abs_best",
            )
            if c in show.columns
        ]
        print(show[cols].to_string(index=False))

    if not all_picks:
        return 1

    grid_df = pd.concat(all_grid, ignore_index=True)
    picks_df = pd.concat(all_picks, ignore_index=True)
    # store compact picks only as main artefact (full grid is large)
    picks_df.to_csv(config.ANALYSIS_DIR / "group_threshold_adaptation.csv", index=False)
    # comparison table for target 0.02
    cmp_rows = picks_df[
        (picks_df["pick"] == "cof_target") & (picks_df["target_eod_abs"] == 0.02)
    ]
    cmp_rows.to_csv(
        config.ANALYSIS_DIR / "group_threshold_vs_shared_cof02.csv", index=False
    )

    # figure: cost at |EOD|<=2% shared vs group (xgboost)
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sub = picks_df[
        (picks_df["model"] == "xgboost")
        & (picks_df["pick"] == "cof_target")
        & (picks_df["feasible"] == True)  # noqa: E712
    ]
    if not sub.empty:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for policy, g in sub.groupby("policy"):
            ax.plot(
                g["target_eod_abs"],
                g["cost_of_fairness_mean"],
                "o-",
                label=policy.replace("_", " "),
            )
        ax.set_xlabel("Target |EOD|")
        ax.set_ylabel("Cost of fairness (mean util)")
        ax.set_title("COVID XGB: shared vs group thresholds (accept≥50%)")
        ax.legend(frameon=False)
        fig.tight_layout()
        path = fig_dir / "group_threshold_cof_xgboost_covid.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"Wrote {path}")

    write_json(
        config.ANALYSIS_DIR / "group_threshold_meta.json",
        {
            "definition": (
                "Group thresholds: accept if PD < τ_g for gender g. "
                "EO gap uses acceptance among non-defaults (y=0)."
            ),
            "min_accept": MIN_ACCEPT,
            "targets": list(TARGETS),
            "note": (
                "Group-specific equal-opportunity thresholds fit on the evaluation scores; "
                "our EO coding is y=0 acceptance, so group thresholds match the lab metric directly."
            ),
            "fairlearn": "not required for this script",
        },
    )
    print(f"\nWrote {config.ANALYSIS_DIR / 'group_threshold_adaptation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
