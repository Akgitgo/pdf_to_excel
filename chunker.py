"""
chunker.py
──────────
Stage 2: raw text rows → overlapping chunks.

WHY CHUNK:
An embedding model maps text → a fixed-length vector.
If you feed the entire PDF as one string, the vector becomes a blurry
average of every topic — retrieval precision collapses.
Chunking keeps each vector semantically focused on a small window of rows.

WHY OVERLAP:
A fact that straddles a chunk boundary (last line of chunk N, first of N+1)
would be split in half and lost as a coherent unit.
Overlap ensures boundary content appears whole in at least one chunk.
"""


def chunk_rows(rows: list[list[str]], chunk_size: int = 20, overlap: int = 4) -> list[dict]:
    """
    Parameters
    ──────────
    rows       : list of row-as-list-of-cells from the PDF
    chunk_size : number of rows per chunk
    overlap    : rows shared between consecutive chunks

    Returns
    ───────
    List of chunk dicts:
        {
            "chunk_id": int,
            "rows": [[cell, ...], ...],     # the raw cells
            "text": str,                    # rows joined as plain text for embedding
        }
    """
    chunks = []
    step = chunk_size - overlap          # how far to advance the window each time
    i = 0
    chunk_id = 0
    while i < len(rows):
        window = rows[i: i + chunk_size]
        # Flatten each row's cells with a tab separator so the embedding
        # sees "column A  column B  column C" as one line.
        text = "\n".join("\t".join(row) for row in window)
        chunks.append({
            "chunk_id": chunk_id,
            "rows": window,
            "text": text,
        })
        i += step
        chunk_id += 1
    return chunks


def chunk_text_blocks(blocks: list[dict], chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    """
    Character-level chunker for unstructured text blocks (when no table is
    detected). Works the same sliding-window logic but on raw characters
    instead of rows.

    Used as a fallback when the PDF is a report/essay rather than a table.
    """
    full_text = "\n".join(b["text"] for b in blocks)
    chunks = []
    step = chunk_size - overlap
    i = 0
    chunk_id = 0
    while i < len(full_text):
        window = full_text[i: i + chunk_size]
        chunks.append({"chunk_id": chunk_id, "text": window, "rows": []})
        i += step
        chunk_id += 1
    return chunks
