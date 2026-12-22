#!/usr/bin/env python3
"""Bootstrap CIs for AUC, mid-accept fairness, and cost-of-fairness (saved scores)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.evaluation.bootstrap import (  # noqa: E402
    _point_estimates,
    bootstrap_scores,
    summarize_bootstrap,
)
from src.evaluation.report import write_json  # noqa: E402
from src.io_artifacts import load_scores  # noqa: E402

KEY_METRICS = (
    "auc",
    "mid_eod_abs",
    "mid_dp_abs",
    "cof_0.02_acc50_cost",
    "cof_0.05_acc50_cost",
    "cof_0.02_acc30_cost",
)
CONTRAST_PAIRS = (("oot", "train"), ("covid", "train"), ("covid", "oot"))


def main() -> int:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict] = []
    all_boot_rows: list[pd.DataFrame] = []

    print(f"Bootstrap n={config.BOOTSTRAP_N}, seed={config.BOOTSTRAP_SEED}")
    for model in config.BOOTSTRAP_MODELS:
        for window in config.BOOTSTRAP_WINDOWS:
            print(f"  {model} / {window} …", flush=True)
            scores = load_scores(model, window)
            point = _point_estimates(scores)
            boot = bootstrap_scores(scores)
            boot.insert(0, "window", window)
            boot.insert(0, "model", model)
            all_boot_rows.append(boot)
            summary = summarize_bootstrap(boot, point)
            for row in summary:
                row["model"] = model
                row["window"] = window
            all_summaries.extend(summary)

            for m in KEY_METRICS:
                hit = next((r for r in summary if r["metric"] == m), None)
                if hit is None or hit["point"] is None or hit["point"] != hit["point"]:
                    continue
                print(
                    f"    {m}: {hit['point']:.3f}  "
                    f"95% CI [{hit['ci_low']:.3f}, {hit['ci_high']:.3f}]"
                )

    summary_df = pd.DataFrame(all_summaries)
    boot_df = pd.concat(all_boot_rows, ignore_index=True)
    summary_path = config.ANALYSIS_DIR / "bootstrap_summary.csv"
    boot_path = config.ANALYSIS_DIR / "bootstrap_replicates.csv"
    summary_df.to_csv(summary_path, index=False)
    boot_df.to_csv(boot_path, index=False)

    contrasts: list[dict] = []
    for model in config.BOOTSTRAP_MODELS:
        for metric in KEY_METRICS:
            series: dict[str, np.ndarray] = {}
            for window in config.BOOTSTRAP_WINDOWS:
                part = boot_df[(boot_df["model"] == model) & (boot_df["window"] == window)]
                series[window] = part[metric].dropna().to_numpy()
            for a, b in CONTRAST_PAIRS:
                if len(series.get(a, [])) == 0 or len(series.get(b, [])) == 0:
                    continue
                n = min(len(series[a]), len(series[b]))
                diff = series[a][:n] - series[b][:n]
                lo = float(np.quantile(diff, 0.025))
                hi = float(np.quantile(diff, 0.975))
                contrasts.append(
                    {
                        "model": model,
                        "metric": metric,
                        "contrast": f"{a}_minus_{b}",
                        "diff_mean": float(diff.mean()),
                        "ci_low": lo,
                        "ci_high": hi,
                        "ci_excludes_zero": not (lo <= 0 <= hi),
                    }
                )

    contrast_df = pd.DataFrame(contrasts)
    contrast_path = config.ANALYSIS_DIR / "bootstrap_contrasts.csv"
    contrast_df.to_csv(contrast_path, index=False)

    write_json(
        config.ANALYSIS_DIR / "bootstrap_meta.json",
        {
            "n_boot": config.BOOTSTRAP_N,
            "seed": config.BOOTSTRAP_SEED,
            "models": list(config.BOOTSTRAP_MODELS),
            "windows": list(config.BOOTSTRAP_WINDOWS),
            "note": (
                "Row-level bootstrap within each window on saved scores "
                "(model frozen). Window contrasts use independent bootstrap draws."
            ),
        },
    )

    print(f"\nWrote {summary_path}")
    print(f"Wrote {contrast_path}")
    print("\nContrasts with 95% CI excluding 0 (xgboost):")
    x = contrast_df[contrast_df["model"] == "xgboost"]
    for _, r in x.iterrows():
        mark = "YES" if r["ci_excludes_zero"] else "no"
        print(
            f"  {r['metric']:22s} {r['contrast']:16s} "
            f"{r['diff_mean']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  sig? {mark}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
