"""
Unit tests for exporter.py
"""

import os
import tempfile
import openpyxl
import pytest
from exporter import export_to_excel, export_to_csv, export_both


def test_export_to_csv():
    headers = ["Name", "Age", "Role"]
    rows = [["Alice", "30", "Developer"], ["Bob", "25"]]  # padded automatically

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test.csv")
        export_to_csv(headers, rows, csv_path)

        assert os.path.exists(csv_path)
        with open(csv_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]

        assert lines[0] == "Name,Age,Role"
        assert lines[1] == "Alice,30,Developer"
        assert lines[2] == 'Bob,25,""' or lines[2] == "Bob,25,"


def test_export_to_excel():
    headers = ["ID", "Status", "Value"]
    rows = [["101", "Active", "500.00"], ["102", "Pending", "1250.00"]]

    with tempfile.TemporaryDirectory() as tmpdir:
        xlsx_path = os.path.join(tmpdir, "test.xlsx")
        export_to_excel(headers, rows, xlsx_path)

        assert os.path.exists(xlsx_path)

        # Inspect workbook using openpyxl
        wb = openpyxl.load_workbook(xlsx_path)
        ws = wb.active

        assert ws.cell(row=1, column=1).value == "ID"
        assert ws.cell(row=1, column=2).value == "Status"
        assert ws.cell(row=2, column=1).value == "101"
        assert ws.cell(row=3, column=3).value == "1250.00"


def test_export_both():
    headers = ["Col_1", "Col_2"]
    rows = [["A", "B"]]

    paths = export_both(headers, rows, base_name="unit_test_output")

    assert os.path.exists(paths["excel"])
    assert os.path.exists(paths["csv"])

    # Clean up output artifacts
    if os.path.exists(paths["excel"]):
        os.remove(paths["excel"])
    if os.path.exists(paths["csv"]):
        os.remove(paths["csv"])
