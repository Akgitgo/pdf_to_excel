"""
Unit tests for vectorizer.py
"""

import os
import tempfile
import numpy as np
import pytest
from vectorizer import embed_chunks, embed_query, VectorStore


def test_embed_chunks_and_query():
    chunks = [
        {"chunk_id": 0, "text": "Invoice number INV-1001 for Acme Corp"},
        {"chunk_id": 1, "text": "Payment received on 2024-05-10 for order"},
    ]

    embeddings = embed_chunks(chunks)
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (2, 384)

    q_vec = embed_query("invoice payment")
    assert isinstance(q_vec, np.ndarray)
    assert q_vec.shape == (1, 384)


def test_vector_store_build_and_search():
    chunks = [
        {"chunk_id": 0, "text": "Invoice date 2024-01-15 total $5000", "rows": [["2024-01-15", "$5000"]]},
        {"chunk_id": 1, "text": "Employee list John Doe Engineer", "rows": [["John Doe", "Engineer"]]},
    ]
    embeddings = embed_chunks(chunks)

    store = VectorStore()
    store.build(chunks, embeddings)

    assert store.index.ntotal == 2
    assert store.dim == 384

    q_vec = embed_query("financial amount invoice")
    results = store.search(q_vec, k=1)

    assert len(results) == 1
    assert results[0]["chunk_id"] == 0
    assert "similarity_score" in results[0]


def test_vector_store_save_and_load():
    chunks = [
        {"chunk_id": 0, "text": "Sample text for index serialization test", "rows": []}
    ]
    embeddings = embed_chunks(chunks)

    store = VectorStore()
    store.build(chunks, embeddings)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "test_store")
        store.save(save_path)

        loaded_store = VectorStore()
        loaded_store.load(save_path)

        assert loaded_store.index.ntotal == 1
        assert loaded_store.dim == 384
        assert loaded_store.chunks[0]["text"] == chunks[0]["text"]
