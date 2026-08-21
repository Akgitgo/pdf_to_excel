"""
rag_pipeline.py
───────────────
The RAG core — built from scratch, zero frameworks.

WHAT RAG MEANS HERE (different from chatbot RAG):
  In a chatbot RAG, you retrieve relevant text chunks and send them to an
  LLM to generate a natural-language answer.

  HERE, the task is structured:  PDF → clean tabular data → Excel.
  So "generation" means: reconstruct the clean table from retrieved chunks,
  not write prose. The LLM role is replaced by:
    1. Retrieval  → vector similarity finds the right chunks
    2. Assembly   → merge chunks back into ordered rows
    3. Cleaning   → normalize cells (strip noise, fix types)
    4. Fallback   → if a local LLM is available, use it to clean messy rows

  This is called "RAG for structured extraction" and is a valid, real
  pattern used in document intelligence systems.

LOCAL LLM FALLBACK (no API key):
  If Ollama is running locally with gemma2:2b or qwen2:1.5b pulled,
  we hit http://localhost:11434/api/generate — no key, no internet.
  If Ollama is NOT available, we skip LLM cleaning gracefully.
  The system works perfectly without it; LLM just improves messy rows.
"""

import re
import json
import urllib.request
import urllib.error
from vectorizer import VectorStore, embed_query

# ─────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────

def retrieve_relevant_chunks(store: VectorStore, query: str, k: int = 10) -> list[dict]:
    """
    Embed the query → search FAISS → return top-k matching chunks.
    Each chunk has .rows (list of rows) and .text (flat string).
    """
    q_vec = embed_query(query)
    return store.search(q_vec, k=k)


def retrieve_all_data_chunks(store: VectorStore) -> list[dict]:
    """
    Retrieve ALL chunks in order (for full-document reconstruction).
    We embed a generic "data rows table" query to pull everything with
    any table-like content, then sort by chunk_id to restore original order.
    """
    all_chunks = retrieve_relevant_chunks(
        store,
        query="data rows table values records entries",
        k=store.index.ntotal if store.index else 50,
    )
    # Sort by original chunk_id so rows appear in document order
    all_chunks.sort(key=lambda c: c["chunk_id"])
    return all_chunks


# ─────────────────────────────────────────────────────────────
# ASSEMBLY
# ─────────────────────────────────────────────────────────────

def assemble_rows(chunks: list[dict], header_row_idx: int | None = None, all_raw_rows: list[list[str]] | None = None) -> list[list[str]]:
    """
    Merges chunks back into a flat list of rows.
    - Skips the header row (already extracted separately).
    - Deduplicates rows that appear in overlapping chunks.
    """
    seen: set[str] = set()
    all_rows: list[list[str]] = []

    header_key = None
    if header_row_idx is not None and all_raw_rows and 0 <= header_row_idx < len(all_raw_rows):
        header_key = "\t".join(all_raw_rows[header_row_idx])

    for chunk in chunks:
        for row in chunk.get("rows", []):
            key = "\t".join(row)
            if key in seen or (header_key and key == header_key):
                continue
            seen.add(key)
            all_rows.append(row)

    return all_rows


# ─────────────────────────────────────────────────────────────
# CELL CLEANING
# ─────────────────────────────────────────────────────────────

def clean_cell(value: str) -> str:
    """
    Normalize a single cell value:
      - Strip whitespace
      - Remove non-printable characters
      - Collapse multiple internal spaces
    """
    v = value.strip()
    v = re.sub(r"[^\x20-\x7E]", "", v)   # remove non-printable ASCII
    v = re.sub(r"  +", " ", v)            # collapse multiple spaces
    return v.strip()


def clean_row(row: list[str]) -> list[str]:
    return [clean_cell(c) for c in row]


def clean_table(rows: list[list[str]]) -> list[list[str]]:
    """Apply clean_row to every row, drop rows that are entirely empty."""
    cleaned = [clean_row(r) for r in rows]
    return [r for r in cleaned if any(c for c in r)]


# ─────────────────────────────────────────────────────────────
# LOCAL LLM FALLBACK (Ollama — no API key)
# ─────────────────────────────────────────────────────────────

OLLAMA_URL = "http://localhost:11434/api/generate"
# Preference order: smallest → fastest on CPU
PREFERRED_MODELS = ["gemma2:2b", "qwen2:1.5b", "gemma:2b", "llama3.2:1b"]


def _ollama_available() -> bool:
    try:
        req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return req.status == 200
    except Exception:
        return False


def _ollama_models() -> list[str]:
    try:
        req = urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        data = json.loads(req.read())
        return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def _pick_model(available: list[str]) -> str | None:
    for preferred in PREFERRED_MODELS:
        for m in available:
            if preferred.lower() in m.lower():
                return m
    return available[0] if available else None


def _call_ollama(prompt: str, model: str) -> str:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 256},
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
            return result.get("response", "").strip()
    except Exception:
        return ""


def llm_clean_row(row: list[str], headers: list[str], model: str) -> list[str]:
    """
    Ask the local LLM to clean/normalize a single messy row.
    Prompt is minimal to keep latency low.
    Falls back to the original row if LLM response can't be parsed.
    """
    row_text = " | ".join(row)
    header_text = " | ".join(headers)
    prompt = (
        f"You are a data cleaning assistant. "
        f"Given this table row with columns [{header_text}], "
        f"fix any obvious OCR errors, normalize dates to YYYY-MM-DD, "
        f"normalize amounts to numeric, remove stray characters. "
        f"Return ONLY the cleaned cells separated by ' | ', no explanation.\n"
        f"Row: {row_text}\nCleaned:"
    )
    response = _call_ollama(prompt, model)
    if not response:
        return row
    parts = [p.strip() for p in response.split("|")]
    if len(parts) == len(row):
        return parts
    return row   # fallback to original if LLM gives wrong column count


# ─────────────────────────────────────────────────────────────
# MAIN RAG FUNCTION
# ─────────────────────────────────────────────────────────────

def run_rag_pipeline(
    store: VectorStore,
    all_raw_rows: list[list[str]],
    headers: list[str],
    header_row_idx: int | None,
    use_llm_cleaning: bool = True,
) -> list[list[str]]:
    """
    Full pipeline:
      1. Retrieve all data chunks from the vector store (in order)
      2. Assemble into flat row list (deduplicating overlap)
      3. Clean cells (regex-based)
      4. Optionally run LLM cleaning on each row (if Ollama available)

    Returns: list of clean data rows (NO header row — that's added by the
    exporter separately).
    """
    # Step 1 — Retrieve
    chunks = retrieve_all_data_chunks(store)

    # Step 2 — Assemble
    if chunks and any(c.get("rows") for c in chunks):
        rows = assemble_rows(chunks, header_row_idx, all_raw_rows)
    else:
        # If chunks had no rows (text-mode fallback), use the raw rows directly
        rows = [r for i, r in enumerate(all_raw_rows) if i != header_row_idx]

    # Step 3 — Basic clean
    rows = clean_table(rows)

    # Step 4 — LLM cleaning (optional, graceful fallback)
    if use_llm_cleaning and _ollama_available():
        available = _ollama_models()
        model = _pick_model(available)
        if model:
            rows = [llm_clean_row(row, headers, model) for row in rows]

    return rows
