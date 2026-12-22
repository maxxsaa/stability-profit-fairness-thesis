# Data

Place the raw Bondora loan book here as:

```
data/LoanData_Bondora.csv
```

Source: the public historical Bondora loan book on Kaggle,
`sid321axn/bondora-peer-to-peer-lending-loan-data` (historical public schema
with `Gender` and `Age`). The file is not redistributed with this package.

Alternatively, set `BONDORA_DATA_DIR` to any folder containing the CSV:

```bash
export BONDORA_DATA_DIR=/path/to/folder
```

## Dictionary

See [`../docs/DATA_DICTIONARY.md`](../docs/DATA_DICTIONARY.md) for every raw
column, its role in the analysis, and the derived analysis-frame variables.

## Accepted layouts

The loader in `src/raw_io.py` accepts both common export layouts:

- comma-separated UTF-8 with ISO dates (`YYYY-MM-DD`);
- semicolon-separated latin-1 with `dd/mm/yy` dates.

The analysis uses columns including `LoanDate`, `DefaultDate`, `Status`,
`UserName`, `Gender`, `Age`, `Country`, `NewCreditCustomer`, `Amount`,
`LoanDuration`, `IncomeTotal`, `LiabilitiesTotal`, `VerificationType`,
`Education`, `HomeOwnershipType`, `EmploymentDurationCurrentEmployer`, and the
previous-loan history fields listed in `MODEL_FEATURES` in `src/config.py`.

## Quick check

From the package root:

```bash
python scripts/smoke_check_data.py
```
