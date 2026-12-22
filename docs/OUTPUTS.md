# Pipeline outputs

All generated files live under `outputs/analysis/` (override with
`BONDORA_OUTPUT_DIR`). Every stage is an independent script that reads the raw
data or earlier artefacts and writes its results; `scripts/run_all.py` runs them
in the order below.

| Step / script | Main outputs |
|---|---|
| `smoke_check_data.py` | Console preflight only (row count, dates, gender coding, windows) |
| `build_analysis_dataset.py` | `analysis_frame.parquet`, `analysis_summary.json` |
| `run_baseline_frontier.py` | `models/`, `scores/`, `frontiers_baseline.csv`, `frontier_window_summary.json`, `run_manifest.json` |
| `run_utility_sensitivity.py` | `utility_sensitivity.csv`, `utility_sensitivity_covid_minus_train.csv`, `utility_sensitivity_meta.json`, figures |
| `run_adaptation.py` | adaptation models/scores, `frontiers_adaptation.csv`, `adaptation_summary.json`, `adaptation_meta.json`, figures |
| `run_cost_of_fairness.py` | `cost_of_fairness.csv`, level/delta/percent matrices by model and floor, `cost_of_fairness_meta.json`, figures |
| `run_composition_decomposition.py` | `composition_by_window.csv`, `calibration_by_window.csv`, `composition_deltas_vs_train.csv`, `decomposition_deltas_xgb.csv`, `composition_meta.json` |
| `plot_composition_calibration.py` | Composition and calibration figures |
| `run_bootstrap_uncertainty.py` | `bootstrap_summary.csv`, `bootstrap_contrasts.csv`, `bootstrap_replicates.csv`, `bootstrap_meta.json` |
| `run_robustness_variants.py` | `robustness_midpoints.csv`, `robustness_cost_of_fairness.csv`, `robustness_meta.json`, gender-as-feature scores |
| `plot_frontiers.py` | Fairness-profit frontier figures |
| `run_diagnostics_slices_mix_shift.py` | `matched_accept_slice.csv` (+ detail/compact), `mix_probe_gender_reweight.csv`, `score_shift_summary.csv`, figures |
| `run_group_threshold_adapt.py` | `group_threshold_adaptation.csv`, `group_threshold_vs_shared_cof02.csv`, `group_threshold_meta.json` |
| `run_cluster_bootstrap_audits.py` | `cluster_bootstrap_summary.csv`, `cluster_bootstrap_contrasts.csv`, `cluster_bootstrap_sample_sizes.csv`, `score_psi.csv`, `window_boundary_compare.csv`, `gender2_counts.csv`, `gender2_refit_compare.csv` |
| `run_train_holdout_check.py` | out-of-fold training scores (`xgboost__oof__train.parquet`), `train_holdout_check.csv`, `train_holdout_contrasts.csv` |
| `run_borrower_equal_weight.py` | `borrower_equal_weight_xgboost.csv` |
| `diagnose_gender_regimes.py` | `diagnostics/table_gender_recoding_by_quarter.csv`, `diagnostics/figure_gender_recoding.png`, `thesis_tables/table12_gender_shares.csv` |
| `plot_gender_recoding.py` | `figures/gender_recoding_by_quarter.png` |
| `eod_by_quarter.py` | `diagnostics/table_eod_by_quarter.csv`, `thesis_tables/table12b_eod_by_quarter.csv` |
| `run_gender_honesty_slices.py` | `gender_slices_by_customer.csv`, `gender_slices_oot_regime.csv`, `gender_6m_by_quarter.csv`, `thesis_tables/table13*.csv` |
| `run_age_complement.py` | `age_eo_gap.csv`, `age_eo_acc50.csv`, `age_young_by_window.csv`, `age_young_within_gender.csv`, `age_young_by_customer.csv`, `age_young_cof.csv`, `thesis_tables/table10*.csv`, `table14*.csv` |
| `run_country_analysis.py` | `country_distribution.csv`, `country_operating_point.csv`, `country_gaps_summary.csv`, `country_gaps_contrasts.csv`, `thesis_tables/table15*.csv` |
| `run_country_deep_dive.py` | `country_profile.csv`, `country_default_strata.csv`, `country_blind_summary.csv`, `country_blind_contrasts.csv`, `loans_per_borrower.csv`, `thesis_tables/table20*.csv`, `table21*.csv` |
| `run_gender_clean_regime.py` | `gender_clean_regime_summary.csv`, `gender_clean_regime_contrasts.csv`, `thesis_tables/table16*.csv` |
| `run_gender_noisy_audit.py` | `gender_noisy_benchmark.csv`, `gender_noisy_audit.csv`, `thesis_tables/table17*.csv` |
| `run_age_blind.py` | `age_blind_summary.csv`, `age_blind_contrasts.csv`, `age_blind_bands.csv`, `thesis_tables/table18*.csv` |
| `run_cof_objective_robustness.py` | `cof_objective_robustness.csv`, `thesis_tables/table19_cof_objective_robustness.csv` |
| `export_thesis_tables.py` | Consolidated tables under `thesis_tables/table*.csv` plus `TABLES.md` |
| `plot_thesis_figures.py` | Final greyscale PNGs under `figures/` for body figures F1-F14 and appendix figures A1-A9 |

## Standalone diagnostics

These scripts are optional and write to `outputs/analysis/diagnostics/`:

| Script | Outputs |
|---|---|
| `scripts/diagnostics/audit_missingness_profit.py` | `missingness_by_column_post2017.csv`, `predictor_candidates_audit.csv`, `profit_fields_audit.csv`, `audit_summary.json` |
| `scripts/diagnostics/diagnose_extensions.py` | `gender_person_transitions.csv`, `gender_break_jumps.csv`, `gender_mixture_cells.csv`, `gender_mixture_weights.csv`, `gender_proxy.csv`, `age_ee_young_strata.csv`, `country_channel_logistic.csv` |
| `scripts/diagnostics/diagnose_relabel_gender.py` | `gender_relabel_gap.csv`, `gender_missing_ceiling.csv` |

## Manuscript sync

The thesis source (separate from this package) reads the CSVs under
`outputs/analysis/thesis_tables/` to update its LaTeX numbers. Regenerating the
package outputs and rerunning that sync script keeps the manuscript and code in
step.
