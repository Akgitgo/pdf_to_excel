"""
pdf_parser.py
─────────────
Stage 1: PDF → raw text blocks & table row extraction.

Uses pdfplumber as the primary table extractor (with precise layout & gridline support)
and pypdf as a fast fallback for text block parsing.
"""

import re
from pathlib import Path
from pypdf import PdfReader
import pdfplumber


def extract_blocks(pdf_path: str) -> list[dict]:
    """
    Reads every page of the PDF using pypdf and returns a list of block dicts.
    One block = one page.
    """
    reader = PdfReader(pdf_path)
    blocks = []
    for page_num, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        blocks.append({
            "page": page_num,
            "text": "\n".join(lines),
            "lines": lines,
        })
    return blocks


def extract_tables_pdfplumber(pdf_path: str) -> list[list[str]]:
    """
    Extracts structured tables from the PDF using pdfplumber layout engine.
    Returns a list of rows, where each row is a list of cell strings.
    """
    rows = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    for raw_row in table:
                        if not raw_row:
                            continue
                        # Clean cell values
                        cleaned_row = [str(cell).strip() if cell is not None else "" for cell in raw_row]
                        # Filter out rows that are entirely empty or have < 2 non-empty cells
                        non_empty = [c for c in cleaned_row if c]
                        if len(non_empty) >= 2:
                            rows.append(cleaned_row)
    except Exception:
        pass
    return rows


def extract_tables_heuristic(blocks: list[dict]) -> list[list[str]]:
    """
    Lightweight text-based table detector.
    Splits text lines on tabs or 2+ consecutive spaces.
    Used when pdfplumber does not detect explicit grid tables.
    """
    rows = []
    for block in blocks:
        for line in block["lines"]:
            cells = re.split(r"\s{2,}|\t", line)
            cells = [c.strip() for c in cells if c.strip()]
            if len(cells) >= 2:
                rows.append(cells)
    return rows


def extract_tables_hybrid(pdf_path: str, blocks: list[dict]) -> tuple[list[list[str]], str]:
    """
    Primary strategy: pdfplumber grid table extraction.
    Fallback strategy: pypdf regex heuristic splitting.

    Returns:
        (rows, method_used) where method_used is 'pdfplumber' or 'heuristic'
    """
    plumber_rows = extract_tables_pdfplumber(pdf_path)
    if len(plumber_rows) >= 2:
        return plumber_rows, "pdfplumber"

    heuristic_rows = extract_tables_heuristic(blocks)
    return heuristic_rows, "heuristic"


def is_scanned_pdf(blocks: list[dict]) -> bool:
    """
    Returns True if the total extracted text across all pages is under 20 characters,
    indicating an image-based scanned PDF that requires OCR preprocessing.
    """
    total_chars = sum(len(b.get("text", "").strip()) for b in blocks)
    return total_chars < 20
