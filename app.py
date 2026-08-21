"""
app.py  ── Streamlit UI
────────────────────────
Wires every stage into one clean interface:
  Upload PDF → Process → Preview → Download Excel / CSV

No API keys. No external services. Runs fully offline after pip install.
"""

import os
import tempfile
import streamlit as st

from pdf_parser import extract_blocks, extract_tables_hybrid, is_scanned_pdf
from chunker import chunk_rows, chunk_text_blocks
from vectorizer import embed_chunks, VectorStore
from header_detector import detect_header_row, generate_headers
from rag_pipeline import run_rag_pipeline
from exporter import export_both

st.set_page_config(
    page_title="PDF → Excel Converter",
    page_icon="📊",
    layout="wide",
)

# ── Session state ─────────────────────────────────────────────────────────
# Streamlit re-runs top-to-bottom on every interaction.
# We persist expensive objects (vectorstore, headers, rows) in session_state
# so they survive button clicks without re-embedding.
for key in ("headers", "data_rows", "store", "pdf_name", "processed", "extraction_method"):
    if key not in st.session_state:
        st.session_state[key] = None
if "processed" not in st.session_state:
    st.session_state.processed = False

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 PDF → Excel")
    st.caption("Fully offline · No API keys · FAISS vector store")
    st.divider()

    st.subheader("Settings")
    chunk_size = st.slider("Chunk size (rows)", 5, 50, 20,
                            help="How many rows per vector chunk. Smaller = more precise retrieval.")
    overlap = st.slider("Chunk overlap (rows)", 1, 10, 4,
                         help="Rows shared between consecutive chunks to avoid boundary splits.")
    top_k = st.slider("Retrieval k", 5, 30, 10,
                       help="How many chunks to retrieve from FAISS per query.")
    use_llm = st.checkbox(
        "Enable local LLM cleaning (requires Ollama)",
        value=False,
        help="If Ollama is running locally with gemma2:2b or qwen2:1.5b, uses it to clean messy cells.",
    )

    st.divider()
    st.markdown("**Local LLM setup (optional)**")
    st.code("# Install Ollama from ollama.com\nollama pull gemma2:2b\n# or\nollama pull qwen2:1.5b", language="bash")

# ── Main area ─────────────────────────────────────────────────────────────
st.header("PDF to Excel / CSV Converter")
st.caption("Upload a text-based PDF (invoices, reports, tables). Scanned/image PDFs need OCR preprocessing.")

uploaded = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded and st.button("🚀 Process PDF", type="primary"):
    st.session_state.processed = False

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        progress = st.progress(0, "Reading PDF...")

        # Stage 1 — Parse
        blocks = extract_blocks(tmp_path)
        
        if is_scanned_pdf(blocks):
            st.error(
                "⚠️ This PDF appears to be a scanned image (no extractable text detected). "
                "Please run OCR (e.g. Tesseract or Adobe OCR) before importing."
            )

        progress.progress(15, "Extracting table rows (pdfplumber + heuristic fallback)...")

        # Stage 2 — Extract rows via pdfplumber layout engine or heuristic fallback
        rows, method = extract_tables_hybrid(tmp_path, blocks)

        if len(rows) < 2:
            st.warning(
                "Could not find clear tabular structure. "
                "The PDF may be image-based (needs OCR) or purely prose. "
                "Falling back to text chunking."
            )
            chunks = chunk_text_blocks(blocks, chunk_size=300, overlap=50)
        else:
            chunks = chunk_rows(rows, chunk_size=chunk_size, overlap=overlap)

        progress.progress(35, "Embedding chunks → building FAISS index...")

        # Stage 3 — Embed
        embeddings = embed_chunks(chunks)

        # Stage 4 — Build vector store
        store = VectorStore()
        store.build(chunks, embeddings)

        progress.progress(60, "Detecting column headers...")

        # Stage 5 — Header detection
        header_row_idx = detect_header_row(rows) if rows else None
        headers = generate_headers(rows, header_row_idx)

        progress.progress(75, "Running RAG pipeline to assemble clean data...")

        # Stage 6 — RAG pipeline
        data_rows = run_rag_pipeline(
            store=store,
            all_raw_rows=rows,
            headers=headers,
            header_row_idx=header_row_idx,
            use_llm_cleaning=use_llm,
        )

        progress.progress(95, "Saving to session...")

        st.session_state.headers = headers
        st.session_state.data_rows = data_rows
        st.session_state.store = store
        st.session_state.pdf_name = uploaded.name.replace(".pdf", "")
        st.session_state.extraction_method = method
        st.session_state.processed = True

        progress.progress(100, "Done!")
        st.success(
            f"Extracted **{len(data_rows)} rows** × **{len(headers)} columns** "
            f"from {uploaded.name} (Method: `{method}`)"
        )

    except Exception as e:
        st.error(f"Processing failed: {e}")
        raise
    finally:
        os.remove(tmp_path)

# ── Results ───────────────────────────────────────────────────────────────
if st.session_state.processed:
    headers = st.session_state.headers
    data_rows = st.session_state.data_rows
    pdf_name = st.session_state.pdf_name

    # ── Header editing ──────────────────────────────────────────────
    st.subheader("Column Headers (editable)")
    st.caption("Rename any column before downloading.")
    cols = st.columns(min(len(headers), 6))
    edited_headers = []
    for i, h in enumerate(headers):
        with cols[i % len(cols)]:
            edited = st.text_input(f"Col {i+1}", value=h, key=f"hdr_{i}", label_visibility="collapsed")
            edited_headers.append(edited)

    # ── Data preview ────────────────────────────────────────────────
    st.subheader("Data Preview")
    import pandas as pd
    import numpy as np

    n_cols = len(edited_headers)
    padded = [r + [""] * max(0, n_cols - len(r)) for r in data_rows]
    padded = [r[:n_cols] for r in padded]

    if padded:
        df = pd.DataFrame(padded, columns=edited_headers)
        st.dataframe(df, use_container_width=True, height=350)
        st.caption(f"{len(df)} rows · {len(df.columns)} columns")
    else:
        st.warning("No data rows were extracted. Try adjusting chunk settings.")

    # ── Vector store info ────────────────────────────────────────────
    with st.expander("Vector store stats"):
        store = st.session_state.store
        st.metric("Total vectors in FAISS index", store.index.ntotal if store.index else 0)
        st.metric("Embedding dimension", store.dim)
        st.caption("Each vector = one chunk of rows embedded as a 384-float array by all-MiniLM-L6-v2.")

    # ── Download ─────────────────────────────────────────────────────
    st.subheader("Download")
    if padded:
        paths = export_both(edited_headers, padded, base_name=pdf_name)

        col1, col2 = st.columns(2)
        with col1:
            with open(paths["excel"], "rb") as f:
                st.download_button(
                    "⬇️ Download Excel (.xlsx)",
                    data=f.read(),
                    file_name=f"{pdf_name}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
        with col2:
            with open(paths["csv"], "rb") as f:
                st.download_button(
                    "⬇️ Download CSV (.csv)",
                    data=f.read(),
                    file_name=f"{pdf_name}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    # ── RAG query explorer ───────────────────────────────────────────
    st.divider()
    st.subheader("RAG Query Explorer")
    st.caption("Ask the vector store to retrieve specific rows — this is the RAG in action.")
    query = st.text_input("Search your document data", placeholder="e.g. rows with invoice amounts above 5000")
    if query and st.session_state.store:
        from vectorizer import embed_query
        q_vec = embed_query(query)
        results = st.session_state.store.search(q_vec, k=5)
        for r in results:
            score = r.get("similarity_score", 0)
            st.markdown(f"**Chunk {r['chunk_id']}** — similarity: `{score:.3f}`")
            st.text(r["text"][:300])
            st.divider()
