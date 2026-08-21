"""
Unit tests for rag_pipeline.py
"""

import pytest
from vectorizer import VectorStore, embed_chunks
from rag_pipeline import (
    clean_cell,
    clean_table,
    assemble_rows,
    run_rag_pipeline,
)


def test_clean_cell():
    raw = "   John   Doe  \x00\x1f "
    cleaned = clean_cell(raw)
    assert cleaned == "John Doe"


def test_clean_table():
    rows = [
        ["  Cell 1  ", " Cell 2\t"],
        ["", "   "],  # empty row
        ["Cell 3", "Cell 4"],
    ]
    cleaned = clean_table(rows)
    assert len(cleaned) == 2
    assert cleaned[0] == ["Cell 1", "Cell 2"]
    assert cleaned[1] == ["Cell 3", "Cell 4"]


def test_assemble_rows_dedup():
    chunks = [
        {"chunk_id": 0, "rows": [["Row 1", "Val 1"], ["Row 2", "Val 2"]]},
        {"chunk_id": 1, "rows": [["Row 2", "Val 2"], ["Row 3", "Val 3"]]},  # Row 2 overlaps
    ]

    assembled = assemble_rows(chunks, header_row_idx=None)
    assert len(assembled) == 3
    assert assembled == [
        ["Row 1", "Val 1"],
        ["Row 2", "Val 2"],
        ["Row 3", "Val 3"],
    ]


def test_run_rag_pipeline_end_to_end():
    rows = [
        ["Date", "Amount", "Description"],
        ["2024-01-15", "1000", "Services  "],
        ["2024-01-16", "2500", "Consulting"],
    ]
    headers = ["Date", "Amount", "Description"]

    chunks = [
        {"chunk_id": 0, "text": "2024-01-15 1000 Services", "rows": [rows[1]]},
        {"chunk_id": 1, "text": "2024-01-16 2500 Consulting", "rows": [rows[2]]},
    ]
    embeddings = embed_chunks(chunks)

    store = VectorStore()
    store.build(chunks, embeddings)

    clean_rows = run_rag_pipeline(
        store=store,
        all_raw_rows=rows,
        headers=headers,
        header_row_idx=0,
        use_llm_cleaning=False,
    )

    assert len(clean_rows) == 2
    assert clean_rows[0] == ["2024-01-15", "1000", "Services"]
    assert clean_rows[1] == ["2024-01-16", "2500", "Consulting"]
