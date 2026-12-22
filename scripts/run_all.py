#!/usr/bin/env python3
"""Reproduce the thesis analysis in order.

Runs each step as its own process and writes artefacts under
outputs/analysis/. A full pass refits the models and repeats the 1,000-draw
borrower-cluster bootstrap, so it takes a while.

    python scripts/run_all.py                       # every step
    python scripts/run_all.py --from run_country_analysis
    python scripts/run_all.py --to run_age_complement

The last step redraws every thesis figure, body and appendix, in greyscale,
over the colour plots written by earlier steps. The mapping from scripts to
outputs is in docs/OUTPUTS.md.

Exploratory checks that are not part of the thesis chain live in
scripts/diagnostics/ and are run separately.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = (
    "smoke_check_data",
    "build_analysis_dataset",
    "run_baseline_frontier",
    "run_utility_sensitivity",
    "run_adaptation",
    "run_cost_of_fairness",
    "run_composition_decomposition",
    "plot_composition_calibration",
    "run_bootstrap_uncertainty",
    "run_robustness_variants",
    "plot_frontiers",
    "run_diagnostics_slices_mix_shift",
    "run_group_threshold_adapt",
    "run_cluster_bootstrap_audits",
    "run_train_holdout_check",
    "run_borrower_equal_weight",
    "diagnose_gender_regimes",
    "plot_gender_recoding",
    "eod_by_quarter",
    "run_gender_honesty_slices",
    "run_age_complement",
    "run_country_analysis",
    "run_country_deep_dive",
    "run_gender_clean_regime",
    "run_gender_noisy_audit",
    "run_age_blind",
    "run_cof_objective_robustness",
    "export_thesis_tables",
    "plot_thesis_figures",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Bondora analysis pipeline in order.")
    parser.add_argument("--from", dest="start", default=STEPS[0], choices=STEPS)
    parser.add_argument("--to", dest="stop", default=STEPS[-1], choices=STEPS)
    args = parser.parse_args()
    steps = STEPS[STEPS.index(args.start) : STEPS.index(args.stop) + 1]
    for step in steps:
        print(f"\n=== {step} ===", flush=True)
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / f"{step}.py")],
            cwd=ROOT,
        )
        if completed.returncode != 0:
            print(f"Stopped at {step} (exit {completed.returncode})", flush=True)
            return completed.returncode
    print("\nReproduction finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
