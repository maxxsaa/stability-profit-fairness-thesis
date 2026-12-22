# Architecture

The package separates reusable library code (`src/`) from the ordered analysis
scripts (`scripts/`). Scripts import constants from `src/config.py` and compose
small modules for loading, labels, features, metrics, evaluation, and
persistence.

## Library modules

| Module | Responsibility |
|---|---|
| `src/config.py` | Resolves input/output folders; freezes windows, feature lists, utility defaults, grids, and bootstrap settings |
| `src/raw_io.py` | Detects CSV separator/encoding and parses raw dates for both common Bondora export layouts |
| `src/data.py` | Builds `analysis_frame.parquet`: post-GDPR eligible loans with labels, window flags, gender regime, and recorded-gender flag |
| `src/labels.py` | `eligible_12m` (at least 365 days observed) and `default_12m` (default within 365 days of origination) |
| `src/windows.py` | Inclusive-start, exclusive-end train / out-of-time / COVID masks |
| `src/features.py` | Model feature columns, leakage guard, imputation/scaling/one-hot preprocessing |
| `src/attributes.py` | `AttributeSpec` for gender and age, used when encoding sensitive columns for evaluation |
| `src/io_artifacts.py` | Score-file and model-file naming, borrower descriptors, save/load helpers |
| `src/models/` | `LogisticScorer` and `XGBoostScorer` wrappers with a shared fit/predict interface |
| `src/metrics/` | Equal opportunity and demographic parity gaps; expected-cost utility and descriptive snapshot-cash utility |
| `src/evaluation/frontier.py` | Threshold sweep producing accept rate, AUC, fairness gaps, and expected profit at each cutoff |
| `src/evaluation/cost_of_fairness.py` | Selection of frontier points at target absolute fairness and optional keep-rate floors |
| `src/evaluation/prespecified.py` | Fast metric computation on the dense cutoff grid for the pre-specified contrasts |
| `src/evaluation/cluster_bootstrap.py` | Paired borrower-cluster bootstrap of the pre-specified contrasts across windows |
| `src/evaluation/cluster_stats.py` | Generic paired borrower bootstrap for secondary statistics |
| `src/evaluation/bootstrap.py` | Row-level bootstrap helpers for the earlier interval table |
| `src/evaluation/group_gaps.py` | Shared keep-rate gap and cost-of-fairness helpers for gender, age, and country analyses |
| `src/evaluation/age_bands.py` | Right-open age bands and age equal-opportunity computation |
| `src/evaluation/psi.py` | Population stability index for score distributions |
| `src/evaluation/score_frames.py` | Loads saved score files with borrower descriptors and derived group columns |
| `src/evaluation/report.py` | JSON writing, run manifests, and compact frontier summaries |

## Design notes

- **Gender is held out of the main model.** It is used only in evaluation.
  Every eligible loan is kept regardless of its gender code; fairness metrics
  compare recorded men and recorded women, and code-2 loans are ignored by those
  metrics (they are not dropped from the book because code 2 concentrates in
  later Spanish loans).
- **Country and age are model inputs.** Their gaps are therefore disparities on
  features the score uses, which is different from the held-out gender audit.
  Robustness variants include a country-blind refit and an age-blind refit.
- **Profit is expected ex-ante utility**, `(1-p)*margin - p*loss`, with
  `margin = 0.08 * Amount` and `loss = 0.75 * Amount`, consistent with the
  12-month default label. The break-even PD is `0.08 / (0.08 + 0.75) ≈ 0.096`.
- **Uncertainty respects borrower dependence.** Usernames are resampled with
  replacement; every loan of a drawn borrower enters with that borrower's
  multiplicity, and windows are compared on paired draws.

## Extension points

| Change | Where to edit |
|---|---|
| Add or change a protected attribute | `src/attributes.py` and `src/config.py` |
| Add a fairness or profit metric | `src/metrics/fairness.py` or `src/metrics/profit.py`, then register it in the module dictionary |
| Add a model | Implement `fit`/`predict_proba` in `src/models/__init__.py` and register in `MODEL_REGISTRY` |
| Change windows or utility parameters | `src/config.py` only |
| Add a pipeline stage | Add `scripts/run_<name>.py` and insert its stem into `STEPS` in `scripts/run_all.py` |

## Environment overrides

- `BONDORA_DATA_DIR`: folder containing `LoanData_Bondora.csv`. Defaults to
  `../Data` if present, otherwise `./data`.
- `BONDORA_OUTPUT_DIR`: destination for generated artefacts. Defaults to
  `./outputs`.
