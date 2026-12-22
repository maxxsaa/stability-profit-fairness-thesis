"""Tests for raw CSV layout detection and date parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.raw_io import csv_options, parse_dates, read_raw_csv


class RawIoTests(unittest.TestCase):
    def test_reads_comma_iso_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.csv"
            path.write_text(
                "LoanDate,Gender,Country\n2017-06-15,1,EE\n2017-06-16,0,FI\n",
                encoding="utf-8",
            )
            self.assertEqual(csv_options(path), (",", "utf-8"))
            df = read_raw_csv(path, usecols=["LoanDate", "Gender"])
            self.assertEqual(len(df), 2)
            self.assertEqual(parse_dates(df["LoanDate"]).dt.strftime("%Y-%m-%d").tolist(),
                             ["2017-06-15", "2017-06-16"])

    def test_reads_semicolon_latin1_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.csv"
            path.write_bytes(
                ("LoanDate;Gender;Country;City\n"
                 "03/04/16;1;EE;Täli\n"
                 "23/03/16;0;FI;Åbo\n").encode("latin-1")
            )
            self.assertEqual(csv_options(path), (";", "latin-1"))
            df = read_raw_csv(path, usecols=["LoanDate", "Gender"])
            dates = parse_dates(df["LoanDate"])
            self.assertEqual(dates.dt.strftime("%Y-%m-%d").tolist(),
                             ["2016-04-03", "2016-03-23"])


if __name__ == "__main__":
    unittest.main()
