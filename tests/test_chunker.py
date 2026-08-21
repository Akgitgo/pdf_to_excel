"""
Unit tests for chunker.py
"""

import pytest
from chunker import chunk_rows, chunk_text_blocks


def test_chunk_rows_basic():
    rows = [[f"Cell_{r}_{c}" for c in range(3)] for r in range(50)]
    chunks = chunk_rows(rows, chunk_size=20, overlap=4)

    assert len(chunks) > 0
    assert chunks[0]["chunk_id"] == 0
    assert len(chunks[0]["rows"]) == 20
    assert "Cell_0_0" in chunks[0]["text"]
    assert "\t" in chunks[0]["text"]


def test_chunk_rows_overlap():
    rows = [[f"Row_{i}"] for i in range(30)]
    chunk_size = 10
    overlap = 2
    chunks = chunk_rows(rows, chunk_size=chunk_size, overlap=overlap)

    # Step size is 10 - 2 = 8
    # Chunk 0: rows 0..9
    # Chunk 1: rows 8..17
    assert chunks[0]["rows"][-2:] == chunks[1]["rows"][:2]


def test_chunk_rows_empty():
    chunks = chunk_rows([], chunk_size=10, overlap=2)
    assert chunks == []


def test_chunk_text_blocks():
    blocks = [
        {"page": 0, "text": "This is page one of sample text.", "lines": ["This is page one of sample text."]},
        {"page": 1, "text": "This is page two of sample text.", "lines": ["This is page two of sample text."]},
    ]
    chunks = chunk_text_blocks(blocks, chunk_size=30, overlap=5)

    assert len(chunks) > 0
    assert "chunk_id" in chunks[0]
    assert "text" in chunks[0]
