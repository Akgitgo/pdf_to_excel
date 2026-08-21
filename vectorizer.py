"""
vectorizer.py
─────────────
Stage 3 & 4: Chunks → Embeddings → FAISS vector store.

NO API KEY. NO INTERNET AT INFERENCE TIME.
sentence-transformers downloads the model once on first run (~90 MB),
then caches it locally under ~/.cache/huggingface/

HOW THE VECTOR MATH WORKS (the "0s and 1s" intuition):
  - The embedding model maps each text chunk to a list of ~384 floats, e.g.:
      "Invoice Date  Amount  Vendor" → [0.12, -0.44, 0.87, ...]
  - FAISS stores all those vectors in an index (think: a giant matrix).
  - When you query "find rows that look like a date column", your query
    text is also embedded → same kind of vector → FAISS does dot-product /
    cosine similarity across ALL stored vectors in milliseconds.
  - Chunks whose meaning is close to the query get HIGH similarity scores.
  - That's it — no magic, just geometry in high-dimensional space.

ABOUT FAISS (Facebook AI Similarity Search):
  - Pure C++ under the hood, Python bindings.
  - IndexFlatL2 = brute-force exact nearest-neighbour search (L2 distance).
  - For our scale (hundreds of chunks from a PDF), this is perfectly fast.
  - Production systems use approximate indexes (IVF, HNSW) for millions of
    vectors — but exact search is always the correct baseline to start with.
"""

import numpy as np
import faiss
import pickle
import os
from sentence_transformers import SentenceTransformer

# Model that runs 100% locally, no API key, fast on CPU.
# 384-dim vectors, strong semantic understanding, ~90 MB download.
MODEL_NAME = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None   # module-level cache so we load once


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_chunks(chunks: list[dict]) -> np.ndarray:
    """
    Takes a list of chunk dicts (must have "text" key).
    Returns a float32 numpy array of shape (num_chunks, embedding_dim).

    Each ROW of the array is one chunk's embedding vector.
    """
    model = _get_model()
    texts = [c["text"] for c in chunks]
    # encode() returns shape (N, 384) — already numpy float32
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Embeds a single query string.
    Returns shape (1, 384) — FAISS expects a 2-D array even for one query.
    """
    model = _get_model()
    vec = model.encode([query], convert_to_numpy=True)
    return vec.astype(np.float32)


class VectorStore:
    """
    Wraps a FAISS index + the original chunk list so we can retrieve
    the actual text/rows that correspond to the nearest vectors.
    """

    def __init__(self):
        self.index: faiss.IndexFlatL2 | None = None
        self.chunks: list[dict] = []
        self.dim: int = 0

    def build(self, chunks: list[dict], embeddings: np.ndarray):
        """
        Builds the FAISS index from pre-computed embeddings.
        dim = number of floats per embedding vector (384 for MiniLM).
        IndexFlatL2 does exact search — no approximation, no training needed.
        """
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dim)
        self.index.add(embeddings)           # add all vectors to the index
        self.chunks = chunks

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[dict]:
        """
        Returns the k chunks whose vectors are closest to query_vec.
        FAISS returns (distances, indices) — we map indices back to chunks.
        Lower L2 distance = more similar.
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)      # can't ask for more than what's stored
        distances, indices = self.index.search(query_vec, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:                   # FAISS uses -1 for "not found"
                continue
            chunk = self.chunks[idx].copy()
            chunk["similarity_score"] = float(1 / (1 + dist))  # convert L2→similarity
            results.append(chunk)
        return results

    def save(self, path: str):
        """Persist index + chunks to disk so we don't re-embed on every run."""
        faiss.write_index(self.index, path + ".faiss")
        with open(path + ".chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, path: str):
        """Reload from disk."""
        self.index = faiss.read_index(path + ".faiss")
        with open(path + ".chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
        self.dim = self.index.d
