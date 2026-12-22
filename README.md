# Stability of fairness–profit trade-offs in peer-to-peer credit scoring under temporal shift

Replication code for the Master's thesis by Max Salomon (Université libre de
Bruxelles, Solvay Brussels School of Economics and Management). The study asks
how stable a frozen credit score's ranking, group gaps, and cost of fairness
remain across a training window (2017-06 to 2019-03), an out-of-time window
(2019-03 to 2020-03), and the COVID window (2020-03 to 2020-08), and whether
retraining restores them.

This repository contains the analysis code only. The thesis manuscript is not
included. The Bondora loan book is not redistributed.

The code covers the three audit lenses of the paper: country of residence and
age (both model inputs), and gender (held out of the model, with an explicit
account of its recording quality). It is written for Python 3.12.

## Empirical design in brief

| Element | Choice |
|---|---|
| Sample | Granted Bondora loans originated from 2017-06-01, with 12 months of observation before 2021-07-20 |
| Outcome | `default_12m`: default within 365 days of origination |
| Models | Logistic regression and gradient boosting (XGBoost), trained on 14 origination features |
| Fairness | Equal opportunity difference (primary, among non-defaulters); demographic parity (secondary) |
| Profit | Expected cost utility, `margin_rate = 0.08`, `LGD = 0.75`; sensitivity over both parameters |
| Uncertainty | Borrower-level cluster bootstrap (1,000 draws for the pre-specified contrasts) |
| Operating points | 50% keep rate (primary), 30% and 70% as robustness floors |

All frozen windows, feature lists, utility parameters, bootstrap settings, and
grids live in `src/config.py`.

## Repository layout

```
bondora-code/
├── README.md
├── requirements.txt          # direct dependencies, pinned to tested versions
├── requirements.lock.txt     # full resolved environment
├── data/
│   └── README.md             # where to put the raw Bondora CSV (not redistributed)
├── docs/
│   ├── ARCHITECTURE.md       # module map, design, and extension points
│   ├── DATA_DICTIONARY.md    # every raw and derived variable and its role
│   └── OUTPUTS.md            # scripts, generated artefacts, and manuscript mapping
├── src/
│   ├── config.py             # paths, windows, features, metric defaults
│   ├── raw_io.py             # raw CSV layout and date-parser detection
│   ├── data.py               # raw CSV -> analysis_frame.parquet
│   ├── labels.py             # default_12m and 12-month eligibility
│   ├── windows.py            # train / OOT / COVID masks
│   ├── features.py           # feature columns and preprocessing pipeline
│   ├── attributes.py         # protected-attribute specifications
│   ├── io_artifacts.py       # saving/loading score files and fitted models
│   ├── models/               # LogisticScorer, XGBoostScorer
│   ├── metrics/              # fairness and profit metrics
│   └── evaluation/           # frontier, cost of fairness, bootstrap, PSI, age bands
├── scripts/
│   ├── run_all.py            # ordered reproduction of the analysis
│   ├── ...                   # one script per analysis stage
│   └── diagnostics/          # standalone exploratory checks
└── tests/                    # unit tests for metrics, helpers, and raw readers
```

## Requirements

Python 3.12 is recommended (tested on 3.12.6). Install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.lock.txt` records the full environment used for the reported
results. A small number of scripts import `scipy` and `pyarrow` directly; both
are included in `requirements.txt`.

## Data

The raw file is the public historical Bondora loan book, distributed on Kaggle
as `sid321axn/bondora-peer-to-peer-lending-loan-data`. It contains the `Gender`
and `Age` fields used here. The CSV is **not** redistributed with this package.

1. Download `LoanData_Bondora.csv`.
2. Place it at `data/LoanData_Bondora.csv` (next to this README), **or** point
   the code at an existing file with an environment variable:

   ```bash
   export BONDORA_DATA_DIR=/path/to/folder/containing/the/csv
   ```

The loader (`src/raw_io.py`) accepts both formats in circulation: comma-separated
UTF-8 with ISO dates and semicolon-separated latin-1 with `dd/mm/yy` dates. It
also detects the date layout so that ambiguous dates are parsed day-first when
the file uses `dd/mm/yy`.

All 112 raw columns and the seven derived analysis-frame variables are documented
in [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

Before any analysis, check the file:

```bash
python scripts/smoke_check_data.py
```

This prints the row count, loan-date range, gender coding, and window counts.

## Reproducing the results

From the package root:

```bash
python scripts/run_all.py
```

The script runs 29 stages in a fixed order as separate processes. A full pass
refits both models for the baseline and adaptation windows and repeats the
1,000-draw borrower-cluster bootstrap, so it takes a while (roughly dominated by
model fitting and the bootstrap). It writes everything under
`outputs/analysis/`:

- `analysis_frame.parquet` and `analysis_summary.json`
- per-loan score files under `outputs/analysis/scores/` and fitted models under
  `outputs/analysis/models/`
- frontier, cost-of-fairness, adaptation, bootstrap, robustness, and
  lens-specific CSV/JSON files
- thesis-ready tables under `outputs/analysis/thesis_tables/`
- plots under `outputs/analysis/figures/`

To rerun only part of the chain:

```bash
python scripts/run_all.py --from run_country_analysis
python scripts/run_all.py --from run_country_analysis --to run_country_deep_dive
```

The final stage, `plot_thesis_figures.py`, redraws the greyscale manuscript
figures over the colour plots written by earlier stages and should run last.
`docs/OUTPUTS.md` maps each stage to its outputs.

Set `BONDORA_OUTPUT_DIR` to write results somewhere other than `outputs/`.

## Tests

```bash
python -m unittest discover -s tests
```

The suite checks the fairness metrics, cluster-resampling helpers, PSI, age
bands, and the raw CSV/date readers. It does not require the raw data.

## Optional diagnostic checks

Three exploratory scripts in `scripts/diagnostics/` are not part of the thesis
chain and are not called by `run_all.py`:

```bash
python scripts/diagnostics/audit_missingness_profit.py
python scripts/diagnostics/diagnose_extensions.py
python scripts/diagnostics/diagnose_relabel_gender.py
```

- `audit_missingness_profit.py` profiles missingness and code coverage in the
  post-2017 columns used for predictor and profit decisions.
- `diagnose_extensions.py` contains exploratory checks on recording regimes,
  same-borrower transitions, mixture/proxy tests, and country-filter inputs.
- `diagnose_relabel_gender.py` reproduces the partial relabel and missing-women
  ceiling reported in the manuscript appendix.

Their outputs are written under `outputs/analysis/diagnostics/`.

## Determinism and configuration

Random seeds and all frozen choices are set in `src/config.py`. The main ones:

- training, out-of-time, and COVID windows;
- gender recording break dates and age bands;
- the cutoff grid and utility parameters (`margin_rate`, `lgd`);
- bootstrap counts and seeds;
- model feature lists and leakage exclusions.

Change these only if you intend to rerun the design under a different
specification. The analysis code imports constants from `config.py` rather than
hard-coding them in scripts.

## License

The code in this package is released under the MIT License; see [`LICENSE`](LICENSE).
The Bondora loan data are not included and remain subject to their original
terms.
