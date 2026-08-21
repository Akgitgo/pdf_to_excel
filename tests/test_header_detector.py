"""
Unit tests for header_detector.py
"""

import pytest
from header_detector import (
    _score_pattern,
    _type_to_header,
    detect_header_row,
    generate_headers,
)


def test_score_pattern():
    dates = ["2024-01-15", "2024-02-20", "2024-03-10"]
    assert _score_pattern(dates) == "Date"

    amounts = ["$100.00", "5000.50", "25.00"]
    assert _score_pattern(amounts) == "Amount"

    emails = ["alice@example.com", "bob@test.org"]
    assert _score_pattern(emails) == "Email"


def test_type_to_header():
    assert _type_to_header("Date", 0) == "Date"
    assert _type_to_header("Amount", 1) == "Amount"
    assert _type_to_header("Text", 2) == "Description_3"


def test_generate_headers_with_known_header():
    rows = [
        ["Invoice Date", "Invoice Number", "Client Name", "Total Amount"],
        ["2024-01-15", "INV-001", "Acme Corp", "1500.00"],
        ["2024-01-16", "INV-002", "Beta Ltd", "3200.50"],
    ]

    # Row index 0 is clearly the header row
    headers = generate_headers(rows, header_row_idx=0)
    assert headers == ["Invoice_Date", "Invoice_Number", "Client_Name", "Total_Amount"]


def test_generate_headers_inferred():
    rows = [
        ["2024-01-15", "INV-001", "1500.00"],
        ["2024-01-16", "INV-002", "3200.50"],
    ]

    # No header row index provided
    headers = generate_headers(rows, header_row_idx=None)
    assert len(headers) == 3
    assert headers[0] == "Date"
    assert headers[1] == "Reference_ID"
    assert headers[2] == "Amount"


def test_detect_header_row_semantic():
    rows = [
        ["Document Title / Confidential Summary"],
        ["Date", "Reference ID", "Customer Name", "Amount Due"],
        ["2024-01-15", "INV-001", "Acme Corp", "$5,000.00"],
        ["2024-01-16", "INV-002", "Stark Industries", "$12,500.00"],
    ]

    header_idx = detect_header_row(rows)
    assert header_idx == 1
