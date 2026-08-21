"""
header_detector.py
──────────────────
Stage 5: Intelligent column header detection.

This is the core intelligence of the project.

THE PROBLEM:
  PDFs don't have "columns". The text extractor gives us rows of cells like:
      ["2024-01-15", "INV-0042", "Acme Corp", "5000.00", "GST"]
  We need to figure out:
    - Which row IS the header row (if any)?
    - If no header row exists, GENERATE appropriate column names by
      understanding what the data looks like.

TWO-PASS APPROACH:
  Pass 1 — Detect an existing header row using semantic similarity:
      Embed every row's text → find the row most similar to the query
      "column names table header labels" → if score > threshold, use it.

  Pass 2 — If no clear header row found, classify each COLUMN's data type
      using pattern matching (date, amount, ID, name, percentage, etc.)
      and generate a sensible header name from that type.
"""

import re
import numpy as np
from vectorizer import VectorStore, embed_query, embed_chunks


# ─────────────────────────────────────────
# DATA TYPE PATTERNS  (used in Pass 2)
# ─────────────────────────────────────────
PATTERNS = {
    "Date":       r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{2}[-/]\d{2}|"
                  r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b",
    "Amount":     r"^\$?[\d,]+(\.\d{1,2})?$",
    "Percentage": r"^\d+(\.\d+)?%$",
    "ID/Code":    r"^[A-Z]{1,4}[-_]?\d{3,}$",
    "Phone":      r"\+?\d[\d\s\-()]{7,}",
    "Email":      r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    "Integer":    r"^\d{1,6}$",
    "Name":       r"^[A-Z][a-z]+([ ][A-Z][a-z]+){0,3}$",
}

# Fallback names when we have more columns than patterns matched
GENERIC_NAMES = [
    "Column_A", "Column_B", "Column_C", "Column_D", "Column_E",
    "Column_F", "Column_G", "Column_H", "Column_I", "Column_J",
]


def _score_pattern(values: list[str]) -> str:
    """
    Given a list of cell values from ONE column, return the best-matching
    type label by counting which pattern matches the most values.
    """
    # strip empties
    vals = [v.strip() for v in values if v.strip()]
    if not vals:
        return "Text"

    scores = {dtype: 0 for dtype in PATTERNS}
    for val in vals:
        for dtype, pattern in PATTERNS.items():
            if re.search(pattern, val):
                scores[dtype] += 1

    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "Text"
    return best


def _type_to_header(dtype: str, col_index: int) -> str:
    """Map a detected data type to a human-readable column header."""
    mapping = {
        "Date":       "Date",
        "Amount":     "Amount",
        "Percentage": "Percentage",
        "ID/Code":    "Reference_ID",
        "Phone":      "Phone_Number",
        "Email":      "Email_Address",
        "Integer":    "Quantity",
        "Name":       "Name",
        "Text":       f"Description_{col_index + 1}",
    }
    return mapping.get(dtype, f"Column_{col_index + 1}")


def detect_header_row(rows: list[list[str]], threshold: float = 0.35) -> int | None:
    """
    Embeds each row and compares to a "header-like" anchor query.
    Returns the index of the most likely header row, or None if no row
    confidently looks like a header.

    threshold: minimum similarity score to accept a row as a header.
    Lower = more permissive. 0.35 works well empirically across diverse tables.
    """
    if not rows:
        return None

    # Convert rows to text for embedding
    row_texts = [" | ".join(row) for row in rows]
    row_dicts = [{"chunk_id": i, "text": t, "rows": []} for i, t in enumerate(row_texts)]
    embeddings = embed_chunks(row_dicts)

    # Query: what does a header row look like semantically?
    anchor = "column headers table labels field names: Name Date Amount ID Description"
    q_vec = embed_query(anchor)

    # Cosine similarities manually (faster than FAISS for small N)
    # Normalize both sides then dot product = cosine similarity
    norms_rows = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
    norm_q = np.linalg.norm(q_vec) + 1e-9
    sims = (embeddings / norms_rows) @ (q_vec / norm_q).T   # shape (N, 1)
    sims = sims.flatten()

    best_idx = int(np.argmax(sims))
    best_score = float(sims[best_idx])

    if best_score >= threshold:
        return best_idx
    return None


def generate_headers(rows: list[list[str]], header_row_idx: int | None) -> list[str]:
    """
    Main function: given all data rows and the (optional) detected header
    row index, return a clean list of column header strings.

    If header_row_idx is not None → use that row's cells as headers
      (cleaned up: strip whitespace, replace spaces with underscores).
    If None → infer headers from data type analysis of each column.
    """
    if not rows:
        return []

    # Figure out max column count across all rows
    max_cols = max(len(r) for r in rows)

    if header_row_idx is not None:
        raw_headers = rows[header_row_idx]
        headers = []
        for i, h in enumerate(raw_headers):
            clean = re.sub(r"[^\w\s]", "", h).strip().replace(" ", "_")
            headers.append(clean if clean else f"Column_{i + 1}")
        # Pad if some rows have more cols than the header
        while len(headers) < max_cols:
            headers.append(f"Column_{len(headers) + 1}")
        return headers

    # No header row found — classify each column by its data values
    # Transpose: collect all values in column 0, column 1, etc.
    columns: list[list[str]] = [[] for _ in range(max_cols)]
    for row in rows:
        for col_i, cell in enumerate(row):
            columns[col_i].append(cell)

    headers = []
    used_names: dict[str, int] = {}   # handle duplicate generated names

    for col_i, col_values in enumerate(columns):
        dtype = _score_pattern(col_values)
        name = _type_to_header(dtype, col_i)
        # Deduplicate: if "Amount" already used, call next one "Amount_2"
        if name in used_names:
            used_names[name] += 1
            name = f"{name}_{used_names[name]}"
        else:
            used_names[name] = 1
        headers.append(name)

    return headers
