# Data dictionary

This file documents every column in the raw Bondora loan book used by the
replication package and every variable derived from it. It is the reference for
the variables listed in Appendix Table A.1 of the thesis, extended to the full
source file.

## Files and scope

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `data/LoanData_Bondora.csv` (raw, not redistributed) | 179,235 | 112 | One row per granted Bondora loan. Historical public schema with `Gender` and `Age`. |
| `outputs/analysis/analysis_frame.parquet` (derived) | 112,213 | 45 | Analysis sample: post-2017-06-01 loans with 12 months of observation, labels, window flags, and gender-regime tags. Built by `scripts/build_analysis_dataset.py`. |

Raw file source: Kaggle mirror
`sid321axn/bondora-peer-to-peer-lending-loan-data`. The loader in
`src/raw_io.py` accepts both the comma-separated UTF-8 / ISO-date export and the
semicolon-separated latin-1 / `dd/mm/yy` export.

## Sample at a glance

The raw export spans loans originated from 2009-02-28 to 2021-07-19. After the
GDPR cutoff (2017-06-01) and the 12-month observation requirement before the
2021-07-20 snapshot, the analysis frame contains 112,213 loans (latest eligible
loan date 2020-07-20):

| Window | Loan-date range | Loans | 12m default rate |
|---|---|---:|---:|
| Training | 2017-06-01 to 2019-03-01 | 43,496 | 0.308 |
| Out of time | 2019-03-01 to 2020-03-01 | 60,127 | 0.286 |
| COVID | 2020-03-01 to 2020-08-01 | 8,590 | 0.188 |
| All eligible | 2017-06-01 onward | 112,213 | 0.287 |

Windows use an inclusive start and an exclusive end. Gender recording across
the full post-2017 sample falls into three regimes: `pre_break` (before
2017-08-08; 3,492 loans), `sparse` (2017-08-08 to 2019-07-04; 54,826 loans), and
`clean` (from 2019-07-04; 53,895 loans).

## Conventions

- **Missingness** in the raw tables is the share of blank values among the
  142,665 loans originated on or after 2017-06-01. It is shown as orientation, not
  as an imputation rule.
- **Categorical codes** follow the Bondora schema. Some coded fields use `-1`
  for "not filed" (for example `Education` has 729 such loans post-2017). The
  preprocessing pipeline does not recode `-1` to missing; it remains a category
  level alongside genuine values.
- **Dates** in the raw exports are either ISO (`YYYY-MM-DD`) or day-first
  (`dd/mm/yy`). `src/raw_io.py` detects the layout before parsing.
- **Role grouping**: "Model input" means a feature of the primary logistic and
  gradient-boosting models. "Excluded" fields are present in the analysis frame
  but blocked from the feature list to prevent the model from copying Bondora
  pricing. "Evaluation only" fields are used for labels, fairness metrics, or
  secondary descriptive checks.
- **`In analysis frame`** is `yes` when the column is kept in
  `analysis_frame.parquet` (directly or under the same name).

## Raw dataset fields

The table below covers all 112 columns of the raw CSV, grouped by role.

### Identifiers and dates

| Field | Description | Stored type | Missing (%) | In analysis frame |
|---|---|---|---:|---|
| `ReportAsOfEOD` | Date of the loan-book snapshot used to build the labels (2021-07-20). Used to define 12-month eligibility. | string | 0.0 | yes |
| `LoanId` | Unique loan identifier (UUID). | string | 0.0 | no |
| `LoanNumber` | Sequential numeric loan identifier. | integer | 0.0 | no |
| `UserName` | Anonymised borrower identifier; repeated across loans of the same borrower. Used as the cluster unit in the borrower bootstrap. | string | 0.0 | yes |
| `LoanDate` | Loan issue (origination) date. Used to build the train, out-of-time and COVID windows and the 12-month observation check. | string | 0.0 | yes |

### Model inputs (14)

| Field | Description | Stored type | Missing (%) | In analysis frame |
|---|---|---|---:|---|
| `NewCreditCustomer` | True if the borrower had no earlier Bondora loan. | boolean | 0.0 | yes |
| `VerificationType` | How the application was checked, from income not verified to income and expenses verified. | decimal | 0.0 | yes |
| `Age` | Borrower age at application, in years. Model input and the basis of the age-band audit. | integer | 0.0 | yes |
| `Country` | Country of residence: EE (Estonia), FI (Finland) or ES (Spain). Model input and the basis of the country audit. | string | 0.0 | yes |
| `Amount` | Loan amount granted, in euros. Model input and the amount used to compute per-loan utility. | decimal | 0.0 | yes |
| `LoanDuration` | Loan term in months. | integer | 0.0 | yes |
| `Education` | Highest education level (coded). | decimal | 0.0 | yes |
| `EmploymentDurationCurrentEmployer` | Time with the current employer, in bands, or retiree. | string | 0.5 | yes |
| `HomeOwnershipType` | Housing situation (coded), e.g. owner, tenant, living with parents, mortgage. | decimal | 0.0 | yes |
| `IncomeTotal` | Total monthly income declared by the borrower, in euros. | decimal | 0.0 | yes |
| `LiabilitiesTotal` | Total monthly liabilities declared by the borrower, in euros. | decimal | 0.0 | yes |
| `NoOfPreviousLoansBeforeLoan` | Number of earlier Bondora loans. | decimal | 0.0 | yes |
| `AmountOfPreviousLoansBeforeLoan` | Total amount of earlier Bondora loans, in euros. | decimal | 0.0 | yes |
| `PreviousEarlyRepaymentsCountBeforeLoan` | Number of earlier Bondora loans repaid early. | decimal | 0.0 | yes |

### Protected attribute (evaluation only)

| Field | Description | Stored type | Missing (%) | In analysis frame |
|---|---|---|---:|---|
| `Gender` | Recorded gender: 0 = male, 1 = female, 2 = undefined. Held out of the model and used only to measure group gaps. Recording differs by period and is analysed separately. | decimal | 0.0 | yes |

### Outcome and label fields

| Field | Description | Stored type | Missing (%) | In analysis frame |
|---|---|---|---:|---|
| `DefaultDate` | Date the loan defaulted; blank if it had not defaulted by the report date. Source of the 12-month default label. | string | 63.9 | yes |
| `Status` | Loan status at the report date: Current, Late, or Repaid. Used for consistency checks and diagnostic slices. | string | 0.0 | yes |

### Excluded: pricing and rating fields (leakage guard)

| Field | Description | Stored type | Missing (%) | In analysis frame |
|---|---|---|---:|---|
| `Interest` | Contractual annual interest rate set by Bondora (%). Excluded from the model as pricing leakage; retained for descriptive context. | decimal | 0.0 | yes |
| `MonthlyPayment` | Scheduled monthly payment, in euros. Excluded from the model because it embeds the priced interest. | decimal | 0.0 | yes |
| `ExpectedLoss` | Bondora's expected loss. Excluded from the model as pricing leakage. | decimal | 0.0 | yes |
| `LossGivenDefault` | Bondora's assumed loss given default. Excluded from the model as pricing leakage. | decimal | 0.0 | yes |
| `ExpectedReturn` | Bondora's expected return. Excluded from the model as pricing leakage. | decimal | 0.0 | yes |
| `ProbabilityOfDefault` | Bondora's predicted probability of default. Excluded from the model as pricing leakage. | decimal | 0.0 | yes |
| `Rating` | Bondora's risk rating, current version. Excluded from the model as pricing leakage. | string | 0.0 | yes |
| `EL_V0` | Bondora's expected loss, version 0. Excluded from the model as pricing leakage. | decimal | 100.0 | yes |
| `Rating_V0` | Bondora's risk rating, version 0. Excluded from the model as pricing leakage. | string | 100.0 | yes |
| `EL_V1` | Bondora's expected loss, version 1. Excluded from the model as pricing leakage. | decimal | 100.0 | yes |
| `Rating_V1` | Bondora's risk rating, version 1 (empty in this export). Excluded from the model as pricing leakage. | string | 100.0 | yes |
| `Rating_V2` | Bondora's risk rating, version 2 (empty in this export). Excluded from the model as pricing leakage. | string | 100.0 | yes |

### Cashflow and recovery fields (evaluation/descriptive only)

| Field | Description | Stored type | Missing (%) | In analysis frame |
|---|---|---|---:|---|
| `PrincipalRecovery` | Principal recovered after default, in euros. Retained for descriptive context only. | decimal | 63.9 | yes |
| `PrincipalPaymentsMade` | Cumulative principal payments made, in euros. Retained for descriptive context only. | decimal | 0.0 | yes |
| `InterestAndPenaltyPaymentsMade` | Cumulative interest and penalty payments made, in euros. Retained for descriptive context only. | decimal | 0.0 | yes |
| `PrincipalWriteOffs` | Principal written off, in euros. Retained for descriptive context only. | decimal | 72.3 | yes |
| `PrincipalBalance` | Outstanding principal balance, in euros. Retained for descriptive context only. | decimal | 0.0 | yes |
| `InterestAndPenaltyBalance` | Outstanding interest and penalty balance, in euros. Retained for descriptive context only. | decimal | 3.7 | yes |

### Remaining dataset fields (not used in the analysis)

These fields are present in the raw file but are not used in the thesis analysis.

| Field | Description | Stored type | Missing (%) | In analysis frame |
|---|---|---|---:|---|
| `ListedOnUTC` | Timestamp the loan was listed on the platform. | string | 0.0 | no |
| `BiddingStartedOn` | Timestamp bidding on the loan started. | string | 0.0 | no |
| `BidsPortfolioManager` | Number of bids placed by portfolio managers. | integer | 0.0 | no |
| `BidsApi` | Number of bids placed through the API. | integer | 0.0 | no |
| `BidsManual` | Number of bids placed manually. | decimal | 0.0 | no |
| `LoanApplicationStartedDate` | Date and time the loan application was started. | string | 0.0 | no |
| `ContractEndDate` | Date the loan contract ended or was closed. | string | 46.2 | no |
| `FirstPaymentDate` | Date of the first scheduled payment. | string | 0.0 | no |
| `MaturityDate_Original` | Original contractual maturity date. | string | 0.0 | no |
| `MaturityDate_Last` | Latest contractual maturity date after any rescheduling. | string | 0.0 | no |
| `ApplicationSignedHour` | Hour of day the application was signed (0-23). | integer | 0.0 | no |
| `ApplicationSignedWeekday` | Day of week the application was signed (1-7). | integer | 0.0 | no |
| `LanguageCode` | Language code of the borrower or application. | integer | 0.0 | no |
| `DateOfBirth` | Date of birth (blank in this export; age is provided directly). | decimal | 100.0 | no |
| `AppliedAmount` | Amount requested by the borrower, in euros (the granted amount is Amount). | decimal | 0.0 | no |
| `County` | Borrower county (blank in this export). | decimal | 100.0 | no |
| `City` | Borrower city (blank in this export). | decimal | 100.0 | no |
| `UseOfLoan` | Stated purpose of the loan (coded). | integer | 0.0 | no |
| `MaritalStatus` | Marital status (coded). | decimal | 0.0 | no |
| `NrOfDependants` | Number of dependants (coded, mostly missing). | string | 100.0 | no |
| `EmploymentStatus` | Employment status (coded). | decimal | 0.0 | no |
| `EmploymentPosition` | Job position (blank in this export). | decimal | 100.0 | no |
| `WorkExperience` | Total work experience band (mostly missing). | string | 100.0 | no |
| `OccupationArea` | Occupation sector (coded). | decimal | 0.0 | no |
| `IncomeFromPrincipalEmployer` | Monthly income from the main employer, in euros. | decimal | 0.0 | no |
| `IncomeFromPension` | Monthly pension income, in euros. | decimal | 0.0 | no |
| `IncomeFromFamilyAllowance` | Monthly family allowance income, in euros. | decimal | 0.0 | no |
| `IncomeFromSocialWelfare` | Monthly social welfare income, in euros. | decimal | 0.0 | no |
| `IncomeFromLeavePay` | Monthly leave pay, in euros. | decimal | 0.0 | no |
| `IncomeFromChildSupport` | Monthly child support income, in euros. | decimal | 0.0 | no |
| `IncomeOther` | Other monthly income, in euros. | decimal | 0.0 | no |
| `ExistingLiabilities` | Number of existing liabilities or coded liability count. | integer | 0.0 | no |
| `RefinanceLiabilities` | Whether the loan refinances existing liabilities (coded). | integer | 0.0 | no |
| `DebtToIncome` | Debt-to-income band (coded). | decimal | 0.0 | no |
| `FreeCash` | Free-cash band (coded). | decimal | 0.0 | no |
| `MonthlyPaymentDay` | Day of the month the scheduled payment is due. | integer | 0.0 | no |
| `ActiveScheduleFirstPaymentReached` | Whether the first scheduled payment has been reached. | boolean | 0.0 | no |
| `PlannedPrincipalTillDate` | Planned principal repaid to date, in euros. | decimal | 87.5 | no |
| `PlannedInterestTillDate` | Planned interest paid to date, in euros. | decimal | 1.4 | no |
| `LastPaymentOn` | Date of the last payment. | string | 4.3 | no |
| `CurrentDebtDaysPrimary` | Current days past due, primary debt. | decimal | 58.8 | no |
| `DebtOccuredOn` | Date the current primary debt occurred. | string | 58.8 | no |
| `CurrentDebtDaysSecondary` | Current days past due, secondary debt. | decimal | 55.7 | no |
| `DebtOccuredOnForSecondary` | Date the current secondary debt occurred. | string | 55.7 | no |
| `PrincipalOverdueBySchedule` | Principal overdue relative to schedule, in euros. | decimal | 1.2 | no |
| `PlannedPrincipalPostDefault` | Planned principal after default, in euros. | decimal | 63.9 | no |
| `PlannedInterestPostDefault` | Planned interest after default, in euros. | decimal | 63.9 | no |
| `EAD1` | Exposure at default, estimate 1. | decimal | 63.9 | no |
| `EAD2` | Exposure at default, estimate 2. | decimal | 63.9 | no |
| `InterestRecovery` | Interest recovered after default, in euros. | decimal | 63.9 | no |
| `RecoveryStage` | Stage of the recovery process. | decimal | 34.8 | no |
| `StageActiveSince` | Date the current loan stage became active. | string | 31.6 | no |
| `ModelVersion` | Bondora internal model version. | decimal | 0.0 | no |
| `Restructured` | Whether the loan was restructured. | boolean | 0.0 | no |
| `ActiveLateCategory` | Current late-payment category (days bucket). | string | 59.7 | no |
| `WorseLateCategory` | Worst late-payment category reached. | string | 31.3 | no |
| `CreditScoreEsMicroL` | Spanish micro-lending credit score (banded). | string | 0.8 | no |
| `CreditScoreEsEquifaxRisk` | Spanish Equifax risk score (banded). | string | 96.6 | no |
| `CreditScoreFiAsiakasTietoRiskGrade` | Finnish Asiakastieto risk grade. | string | 75.1 | no |
| `CreditScoreEeMini` | Estonian credit score (banded). | decimal | 38.1 | no |
| `InterestAndPenaltyWriteOffs` | Interest and penalty written off, in euros. | decimal | 72.3 | no |
| `PreviousRepaymentsBeforeLoan` | Total amount repaid on earlier Bondora loans, in euros. | decimal | 43.7 | no |
| `PreviousEarlyRepaymentsBefoleLoan` | Amount of earlier loans repaid early, in euros (source column name typo retained). | decimal | 84.4 | no |
| `GracePeriodStart` | Start date of the grace period. | string | 75.1 | no |
| `GracePeriodEnd` | End date of the grace period. | string | 75.1 | no |
| `NextPaymentDate` | Date of the next scheduled payment. | string | 55.2 | no |
| `NextPaymentNr` | Number of the next scheduled payment. | decimal | 25.4 | no |
| `NrOfScheduledPayments` | Number of scheduled payments on the contract. | decimal | 25.4 | no |
| `ReScheduledOn` | Date the payment schedule was last rescheduled. | string | 59.1 | no |
| `PrincipalDebtServicingCost` | Principal debt-servicing cost, in euros. | decimal | 72.3 | no |
| `InterestAndPenaltyDebtServicingCost` | Interest and penalty debt-servicing cost, in euros. | decimal | 72.3 | no |
| `ActiveLateLastPaymentCategory` | Late-payment category at the last payment. | string | 55.7 | no |

## Derived variables in the analysis frame

`analysis_frame.parquet` adds seven columns to the retained raw fields:

| Variable | Type | Definition |
|---|---|---|
| `eligible_12m` | boolean | At least 365 days between `LoanDate` and `ReportAsOfEOD` (2021-07-20). All rows in the analysis frame satisfy this. |
| `default_12m` | integer (0/1) | `eligible_12m` and `DefaultDate` within `[LoanDate, LoanDate + 365 days]`. Primary outcome label. |
| `is_train` | boolean | `LoanDate` in `[2017-06-01, 2019-03-01)`. |
| `is_oot` | boolean | `LoanDate` in `[2019-03-01, 2020-03-01)`. |
| `is_covid` | boolean | `LoanDate` in `[2020-03-01, 2020-08-01)`. |
| `gender_known` | boolean | `Gender` in {0, 1}; used to restrict fairness comparisons to recorded men and women. |
| `gender_regime` | string | `pre_break` if `LoanDate < 2017-08-08`, `sparse` if before 2019-07-04, otherwise `clean`. |

## Notes and known limitations

- `EL_V2` is listed in the leakage blocklist in `src/config.py` and in Table A.1
  of the thesis, but it is not present in the current raw CSV export and is
  therefore absent from the 112-field table above.
- `EL_V0`, `Rating_V0`, `EL_V1`, `Rating_V1`, `Rating_V2`, `DateOfBirth`,
  `County`, `City`, and `EmploymentPosition` are present as columns but are empty
  in the post-2017 book.
- `Gender` is retained in the analysis frame for evaluation, although it is never
  a model feature. Post-2017 codes are 72,830 male (0), 29,269 female (1), and
  10,114 undefined (2) in the analysis frame. All eligible loans are kept
  regardless of gender code; gender metrics compare recorded men and women and
  ignore code 2.
- The raw file has 296 loans from Slovakia (`SK`, all originated in 2014-2015)
  and 45 loans with an empty gender (all pre-2012). None survive the 2017-06-01
  cutoff, so the analysis frame contains only `EE`, `FI`, and `ES`.
- `NewCreditCustomer` is a boolean field. It is fed through the categorical
  preprocessing pipeline together with the other non-numeric inputs.
- `Amount` is the model input and the basis of per-loan utility. `Interest` and
  `MonthlyPayment` are excluded from the model. The cashflow and recovery fields
  are kept for descriptive checks; a snapshot-cash metric is implemented in
  `src/metrics/profit.py` but is not used for the reported results.

