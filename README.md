# PDF to Excel & CSV Converter

> Offline, privacy-first PDF table extractor and RAG processor powered by FAISS, SentenceTransformers, pdfplumber, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-orange)

## Overview

An offline, intelligent PDF document processor that converts unstructured and structured PDF tables into clean Excel (`.xlsx`) and CSV files—running entirely on local CPU with zero API keys or cloud calls.

## Key Features

- **100% Offline & Private:** Runs locally on CPU with zero external API calls
- **Dual-Engine PDF Table Extraction:** Primary parsing via `pdfplumber` with regex token-splitting fallback
- **FAISS Vector Retrieval (RAG):** Sliding-window chunking indexed with FAISS (`IndexFlatL2`) and `all-MiniLM-L6-v2`
- **2-Pass Header Detection:** Semantic cosine similarity against header anchor vectors + data-type pattern matching
- **Optional Local Ollama Cleaning:** Integrates with local Ollama (`gemma2:2b`, `qwen2:1.5b`) for OCR normalization
- **Styled Excel Export:** Formatted `.xlsx` workbooks with header styling, zebra striping, auto column widths, and freeze panes

## Tech Stack

- **Language:** Python
- **PDF & Data:** `pdfplumber`, `pypdf`, `pandas`, `openpyxl`
- **Embeddings & Search:** `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`
- **UI:** Streamlit

## Architecture / Workflow

```text
Upload PDF → pdfplumber / pypdf → Sliding Window Chunker → all-MiniLM-L6-v2 → FAISS (IndexFlatL2) → 2-Pass Header Detector → Optional Ollama Cleaning → Styled Excel / CSV
```

## Installation & Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Roadmap

- [ ] Additional multi-page table merge heuristics

## License & Contributing

Contributions and issues are welcome via pull requests.
