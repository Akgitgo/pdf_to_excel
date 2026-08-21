# 📊 PDF → Excel & CSV Converter

An offline, intelligent PDF document processor that converts unstructured and structured PDF tables into clean Excel (`.xlsx`) and CSV files. Powered by **FAISS** vector search, **SentenceTransformers**, **pdfplumber**, and **Streamlit**.

---

## 🌟 Features

- **100% Offline & Private:** Runs entirely on local CPU. Zero API keys, zero cloud calls, zero data leaks.
- **Dual-Engine PDF Table Extraction:** Primary parsing via `pdfplumber` layout engine with gridline detection, automatically falling back to regex token splitting for plain text tables.
- **FAISS Vector Retrieval (RAG):** Chunks tabular data using a sliding window algorithm and indexes embeddings using FAISS (`IndexFlatL2`) with local `all-MiniLM-L6-v2`.
- **Intelligent Header Detection:** 2-pass semantic header detection using cosine similarity against header anchor vectors, falling back to column data-type pattern matching (Dates, Amounts, Emails, IDs, Names, etc.).
- **Interactive Streamlit Web Dashboard:** 
  - Live progress bar across 6 processing stages.
  - Interactive header editing before export.
  - Data preview table powered by Pandas.
  - RAG Query Explorer to test similarity search across document chunks.
- **Optional Local LLM Cleaning:** Integrates with local Ollama (`gemma2:2b`, `qwen2:1.5b`) for OCR error normalization without sending data outside your machine.
- **Styled Excel Export:** Exports formatted `.xlsx` workbooks with custom header styling, zebra striping, auto column width calculation, and freeze panes.

---

## 🏗️ Architecture & Pipeline

```mermaid
graph TD
    A[Upload PDF] --> B[PDF Parser: pdfplumber / pypdf]
    B --> C[Sliding Window Chunker with Overlap]
    C --> D[Embeddings: all-MiniLM-L6-v2]
    D --> E[FAISS Vector Store: IndexFlatL2]
    E --> F[2-Pass Header Detector]
    F --> G[RAG Assembly & Cell Normalization]
    G --> H[Optional Local Ollama LLM Cleaning]
    H --> I[Styled Excel & CSV Export]
```

---

## 🚀 Quickstart

### 1. Requirements
Ensure Python 3.10+ is installed on your system.

### 2. Installation
Clone or open the project directory and install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Running the App
Launch the Streamlit interface:
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 🧪 Running Unit Tests

The codebase includes a full `pytest` suite covering chunking, header detection, vector embeddings, FAISS indexing, RAG pipeline assembly, and Excel/CSV exporters:

```bash
pytest -v
```

---

## 🧠 Optional: Local LLM Cell Cleaning (Ollama)

To enable AI-powered cell normalization (normalizing messy OCR text, date formats, etc.) 100% locally:

1. Download and install [Ollama](https://ollama.com).
2. Pull a lightweight model:
   ```bash
   ollama pull gemma2:2b
   # or
   ollama pull qwen2:1.5b
   ```
3. Check the **"Enable local LLM cleaning"** box in the Streamlit sidebar settings.

---

## 📁 Repository Structure

```
Pdf_to_Excel/
├── app.py                # Streamlit UI & interactive dashboard
├── pdf_parser.py         # pdfplumber + pypdf hybrid table extraction engine
├── chunker.py            # Sliding window row & text chunking algorithms
├── vectorizer.py         # SentenceTransformer embeddings & FAISS VectorStore
├── header_detector.py    # 2-pass semantic + pattern-based header classification
├── rag_pipeline.py       # RAG assembly, cell normalization, & Ollama integration
├── exporter.py           # openpyxl styled Excel & CSV exporter
├── requirements.txt      # Project dependencies
├── README.md             # Documentation
└── tests/                # Automated pytest unit test suite
    ├── test_chunker.py
    ├── test_header_detector.py
    ├── test_vectorizer.py
    ├── test_rag_pipeline.py
    └── test_exporter.py
```
