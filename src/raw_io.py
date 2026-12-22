"""Read the raw Bondora CSV across the export formats in circulation.

The public Kaggle mirror ships comma-separated UTF-8 data with ISO dates,
while a direct Bondora export uses semicolons, latin-1 text, and dd/mm/yy
dates. Both represent the same loan book, so the reader detects the layout
once here instead of every script guessing.
"""

from __future__ import annotations

import codecs
import re
from pathlib import Path

import pandas as pd

from . import config

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_SLASH_DATE = re.compile(r"^\d{1,2}[/.]\d{1,2}[/.]\d{2,4}")


def _is_utf8(path: Path) -> bool:
    decoder = codecs.getincrementaldecoder("utf-8")()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            try:
                decoder.decode(chunk)
            except UnicodeDecodeError:
                return False
    try:
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def csv_options(path: Path) -> tuple[str, str]:
    """Return (separator, encoding) for the raw export at `path`."""
    with open(path, "r", encoding="latin-1") as handle:
        header = handle.readline()
    separator = ";" if header.count(";") > header.count(",") else ","
    encoding = "utf-8" if _is_utf8(path) else "latin-1"
    return separator, encoding


def read_raw_csv(
    path: Path | None = None,
    *,
    usecols: list[str] | None = None,
    nrows: int | None = None,
    low_memory: bool = False,
) -> pd.DataFrame:
    """Read the raw Bondora loan book, detecting separator and encoding.

    Missing optional columns in `usecols` are ignored so that a stripped export
    can still be read by checks that only need a subset of the schema.
    """
    path = path or config.RAW_LOAN_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Raw Bondora file not found: {path}. "
            "Place LoanData_Bondora.csv under data/ or set BONDORA_DATA_DIR."
        )
    separator, encoding = csv_options(path)
    header = pd.read_csv(path, nrows=0, sep=separator, encoding=encoding).columns.tolist()
    wanted = None if usecols is None else [c for c in usecols if c in header]
    return pd.read_csv(
        path,
        usecols=wanted,
        nrows=nrows,
        sep=separator,
        encoding=encoding,
        low_memory=low_memory,
    )


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse raw loan/default dates, respecting dd/mm/yy and ISO exports.

    `dayfirst` must not be applied blindly to ISO dates (``2017-06-01`` would
    become 6 January), so the date layout is inferred from the first value.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)
    text = series.astype("string").dropna()
    if text.empty:
        return pd.to_datetime(series, errors="coerce")
    first = text.iloc[0].strip()
    dayfirst = bool(_SLASH_DATE.match(first)) and not _ISO_DATE.match(first)
    return pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=dayfirst)
