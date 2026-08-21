"""
exporter.py
───────────
Stage 6: Clean rows + headers → Excel (.xlsx) and CSV (.csv).

Why both formats:
  - Excel (.xlsx) is what most business users open directly; supports
    column width auto-sizing, freeze panes, header styling.
  - CSV is the universal interchange format for databases, pandas, Tableau,
    Google Sheets, etc.

We use openpyxl directly (not pandas ExcelWriter) for control over styling.
"""

import csv
import os
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


def _pad_row(row: list[str], n_cols: int) -> list[str]:
    """Ensure every row has exactly n_cols cells (pad with empty string)."""
    row = list(row)
    while len(row) < n_cols:
        row.append("")
    return row[:n_cols]


def export_to_excel(headers: list[str], rows: list[list[str]], output_path: str) -> str:
    """
    Writes a styled Excel file.
    Returns the output_path (useful for Streamlit download button).
    """
    n_cols = len(headers)
    padded_rows = [_pad_row(r, n_cols) for r in rows]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Extracted Data"

    # ── Header row styling ───────────────────────────────────────────
    header_fill = PatternFill("solid", fgColor="2E75B6")   # blue
    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_i, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_i, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align
        cell.border = border

    ws.row_dimensions[1].height = 22

    # ── Data rows ────────────────────────────────────────────────────
    alt_fill = PatternFill("solid", fgColor="DCE6F1")   # light blue stripe
    data_font = Font(size=10)
    data_align = Alignment(vertical="center")

    for row_i, row in enumerate(padded_rows, start=2):
        fill = alt_fill if row_i % 2 == 0 else PatternFill()
        for col_i, val in enumerate(row, start=1):
            cell = ws.cell(row=row_i, column=col_i, value=val)
            cell.fill = fill
            cell.font = data_font
            cell.alignment = data_align
            cell.border = border

    # ── Auto column width ────────────────────────────────────────────
    for col_i, col in enumerate(ws.columns, start=1):
        max_len = max((len(str(c.value or "")) for c in col), default=8)
        ws.column_dimensions[get_column_letter(col_i)].width = min(max_len + 4, 40)

    # ── Freeze header row ────────────────────────────────────────────
    ws.freeze_panes = "A2"

    wb.save(output_path)
    return output_path


def export_to_csv(headers: list[str], rows: list[list[str]], output_path: str) -> str:
    """Writes a standard CSV file. Returns output_path."""
    n_cols = len(headers)
    padded_rows = [_pad_row(r, n_cols) for r in rows]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(padded_rows)

    return output_path


def export_both(headers: list[str], rows: list[list[str]], base_name: str = "output") -> dict:
    """
    Convenience: export to both formats in one call.
    Returns {"excel": path, "csv": path}
    """
    os.makedirs("outputs", exist_ok=True)
    xlsx_path = f"outputs/{base_name}.xlsx"
    csv_path = f"outputs/{base_name}.csv"
    export_to_excel(headers, rows, xlsx_path)
    export_to_csv(headers, rows, csv_path)
    return {"excel": xlsx_path, "csv": csv_path}
