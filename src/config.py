"""Paths, windows, and frozen design defaults for the Bondora workstream.

Scripts should import constants from here instead of hard-coding column names.
Metric/model *implementations* live under metrics/ and models/; this module only
names the active defaults so they can be swapped later.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BONDORA_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BONDORA_ROOT.parent


def _data_dir() -> Path:
    """Resolve the raw-data folder: env var, ../Data, or ./data."""
    override = os.environ.get("BONDORA_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    for candidate in (REPO_ROOT / "Data", BONDORA_ROOT / "data"):
        if candidate.exists():
            return candidate
    return REPO_ROOT / "Data"


def _output_dir() -> Path:
    override = os.environ.get("BONDORA_OUTPUT_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return BONDORA_ROOT / "outputs"


DATA_DIR = _data_dir()
OUTPUT_DIR = _output_dir()
ANALYSIS_DIR = OUTPUT_DIR / "analysis"

RAW_LOAN_CSV = DATA_DIR / "LoanData_Bondora.csv"

# ---------------------------------------------------------------------------
# Time / outcome
# ---------------------------------------------------------------------------

REPORT_AS_OF = "2021-07-20"
GDPR_CUTOFF = "2017-06-01"

TRAIN_START = "2017-06-01"
TRAIN_END = "2019-03-01"  # exclusive
OOT_START = "2019-03-01"
OOT_END = "2020-03-01"  # exclusive
COVID_START = "2020-03-01"
COVID_END = "2020-08-01"  # exclusive

DEFAULT_HORIZON_DAYS = 365

# ---------------------------------------------------------------------------
# Protected attributes
# ---------------------------------------------------------------------------

# Gender is the held-out audit attribute (never a model input). Age is audited
# both as a model input and, in the age-blind refit, as a held-out attribute.
PRIMARY_ATTRIBUTE = "gender"
SECONDARY_ATTRIBUTE = "age"

GENDER_COL = "Gender"
GENDER_MALE = 0
GENDER_FEMALE = 1
GENDER_UNDEFINED = 2
GENDER_LEVELS_PRIMARY = (GENDER_MALE, GENDER_FEMALE)

# The analysis book keeps every eligible loan whatever its gender code. Gender
# metrics compare recorded men and women; code 2 is ignored by those metrics.
# In the later windows every code-2 loan is Spanish, so dropping them would
# select the book on a recording artefact.
MAIN_SAMPLE_REQUIRE_KNOWN_GENDER = False

# Recording regimes of the public Gender field. Between the two breaks women
# are recorded mainly among new customers; from GENDER_CLEAN_START coverage is
# comparable across customer types.
GENDER_SPARSE_START = "2017-08-08"
GENDER_CLEAN_START = "2019-07-04"

COUNTRY_COL = "Country"
COUNTRIES = ("EE", "FI", "ES")

AGE_COL = "Age"
USERNAME_COL = "UserName"
NEW_CUSTOMER_COL = "NewCreditCustomer"

# Right-open age bands for the age equal-opportunity slices.
AGE_BANDS = (
    (0, 25, "under_25"),
    (25, 35, "25_34"),
    (35, 45, "35_44"),
    (45, 55, "45_54"),
    (55, 200, "55_plus"),
)
AGE_EO_MIN_GOODS = 30

# One window-boundary check: move the OOT/COVID cut one month earlier.
# Train stays put. COVID end stays COVID_END.
BOUNDARY_SHIFT_NAME = "covid_start_minus_1m"
BOUNDARY_OOT_END = "2020-02-01"
BOUNDARY_COVID_START = "2020-02-01"

# Main spec: Gender used for fairness evaluation only (not as a model feature).
INCLUDE_PROTECTED_AS_FEATURE = False

# ---------------------------------------------------------------------------
# Active metric names (implementations registered in metrics/)
# ---------------------------------------------------------------------------

PRIMARY_FAIRNESS_METRIC = "equal_opportunity"
SECONDARY_FAIRNESS_METRIC = "demographic_parity"
PRIMARY_PROFIT_METRIC = "expected_cost_utility"
# Descriptive secondary metric kept in metrics/profit.py: "snapshot_cash"

# Expected-cost utility defaults (sensitivity-test later)
# approve if predicted PD < threshold; portfolio utility sums per-loan utilities
# u = 1[accept] * ((1 - p_hat) * margin - p_hat * loss)
# margin = MARGIN_RATE * Amount; loss = LGD * Amount
UTILITY_MARGIN_RATE = 0.08
UTILITY_LGD = 0.75

# Sensitivity grids (expected_cost_utility)
SENSITIVITY_MARGIN_RATES = (0.04, 0.08, 0.12, 0.16)
SENSITIVITY_LGDS = (0.50, 0.65, 0.75, 0.90)

# Cutoff grid (predicted PD) shared by frontiers, the half-keep point, and the
# cost of fairness.
THRESHOLD_GRID = tuple(round(x, 3) for x in [i / 100 for i in range(5, 81, 1)])

# Adaptation / retrain policies (name → inclusive start, exclusive end)
ADAPTATION_TRAIN_WINDOWS = {
    "train_only": (TRAIN_START, TRAIN_END),          # baseline
    "train_plus_oot": (TRAIN_START, OOT_END),        # expanding
    "oot_only": (OOT_START, OOT_END),                # recent pre-COVID
}
ADAPTATION_EVAL_WINDOW = "covid"

# Fairness targets for cost-of-fairness tables (|Equal Opportunity Difference|)
FAIRNESS_ABS_TARGETS = (0.02, 0.05, 0.10)

# Volume floors. Primary thesis floor = 0.50; 0.30 / 0.70 are robustness.
COST_OF_FAIRNESS_MIN_ACCEPT_RATES = (None, 0.30, 0.50, 0.70)

# Bootstrap uncertainty
BOOTSTRAP_N = 200
BOOTSTRAP_SEED = 42
BOOTSTRAP_MODELS = ("xgboost", "logistic")
BOOTSTRAP_WINDOWS = ("train", "oot", "covid")

# Cluster bootstrap: resample usernames, keep all of their loans.
# Pre-specified contrasts are COVID−train and COVID−OOT on AUC, mid-accept
# |EOD|, and cost of fairness at the 50% floor (targets 0.05 and 0.02).
CLUSTER_BOOTSTRAP_N = 1000
CLUSTER_BOOTSTRAP_SEED = 42
CLUSTER_BOOTSTRAP_MODELS = ("xgboost", "logistic")
CLUSTER_COF_SPECS = ((0.05, 0.50), (0.02, 0.50))

# Cluster bootstrap for the secondary analyses (country, clean-regime gender,
# age, age-blind). Same resampling unit, fewer draws.
SECONDARY_BOOTSTRAP_N = 500
SECONDARY_BOOTSTRAP_SEED = 7

COST_OF_FAIRNESS_THRESHOLD_GRID = THRESHOLD_GRID

# ---------------------------------------------------------------------------
# Model features (post-2017 usable; leakage excluded)
# ---------------------------------------------------------------------------

MODEL_FEATURES = (
    "Age",
    "Country",
    "Education",
    "HomeOwnershipType",
    "EmploymentDurationCurrentEmployer",
    "IncomeTotal",
    "LiabilitiesTotal",
    "Amount",
    "LoanDuration",
    "NewCreditCustomer",
    "VerificationType",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
)

CATEGORICAL_FEATURES = (
    "Country",
    "Education",
    "HomeOwnershipType",
    "EmploymentDurationCurrentEmployer",
    "NewCreditCustomer",
    "VerificationType",
)

NUMERIC_FEATURES = (
    "Age",
    "IncomeTotal",
    "LiabilitiesTotal",
    "Amount",
    "LoanDuration",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
)

# Never use as model features
LEAKAGE_FEATURE_BLOCKLIST = (
    "Rating",
    "Rating_V0",
    "Rating_V1",
    "Rating_V2",
    "ProbabilityOfDefault",
    "ExpectedLoss",
    "ExpectedReturn",
    "EL_V0",
    "EL_V1",
    "EL_V2",
    "Interest",
    "LossGivenDefault",
    "MonthlyPayment",  # soft leakage: embeds priced interest
)

# Useful for secondary profit / descriptives only (not features)
CASHFLOW_EVAL_COLS = (
    "PrincipalPaymentsMade",
    "InterestAndPenaltyPaymentsMade",
    "PrincipalRecovery",
    "PrincipalWriteOffs",
    "PrincipalBalance",
    "InterestAndPenaltyBalance",
    "Interest",
    "MonthlyPayment",
    "Amount",
)
