"""
generate_report.py
-------------------
Builds a timestamped, auto-numbered Excel report from a results dataframe
(not called by run.py or by the runners of the article; kept from the first version).

Naming convention:
    reports/run{N:03d}_{YYYYMMDD_HHMMSS}.xlsx
    e.g. reports/run001_20260709_140532.xlsx

N increments every time a report is generated (tracked in
reports/.run_counter), regardless of date -- so "run 1", "run 2", "run 3"
always means "the 1st time this ran, the 2nd time, etc." in order.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="1F4E78", end_color="1F4E78")
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
TITLE_FONT = Font(name=FONT, bold=True, size=14, color="1F4E78")
SUBTITLE_FONT = Font(name=FONT, italic=True, size=10, color="595959")
NORMAL_FONT = Font(name=FONT, size=10)
BEST_FILL = PatternFill("solid", start_color="C6E0B4", end_color="C6E0B4")
thin = Side(style="thin", color="D9D9D9")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

REPORTS_DIR = Path("reports")
COUNTER_FILE = REPORTS_DIR / ".run_counter"


def _next_run_number() -> int:
    """Reads and increments the persistent run counter."""
    REPORTS_DIR.mkdir(exist_ok=True)
    if COUNTER_FILE.exists():
        n = int(COUNTER_FILE.read_text().strip()) + 1
    else:
        n = 1
    COUNTER_FILE.write_text(str(n))
    return n


def _add_summary_sheet(wb, run_number, timestamp, data_path, n_rows, n_mixes, counts_per_type):
    ws = wb.active
    ws.title = "Run Summary"
    ws["A1"] = f"RPC-ML-2026 — Pipeline Run #{run_number:03d}"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = f"Generated: {timestamp}"
    ws["A2"].font = SUBTITLE_FONT
    ws["A3"] = f"Source data file: {data_path}"
    ws["A3"].font = SUBTITLE_FONT

    rows = [
        ("Metric", "Value"),
        ("Total specimen rows", n_rows),
        ("Unique mixes", n_mixes),
    ]
    for tt, n in counts_per_type.items():
        flag = "OK (>=80)" if n >= 80 else "LOW (<80) - treat as secondary"
        rows.append((f"Rows for test_type = {tt}", f"{n}  [{flag}]"))

    for r, row in enumerate(rows, start=5):
        for c, val in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c, value=val)
            if r == 5:
                cell.font = HEADER_FONT
                cell.fill = HEADER_FILL
            else:
                cell.font = NORMAL_FONT
            cell.border = BORDER
    ws.column_dimensions["A"].width = 32
    ws.column_dimensions["B"].width = 30


def _add_data_sheet(wb, df):
    ws = wb.create_sheet("Data Used (long format)")
    for c, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=1, column=c, value=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center")
    for r, row in enumerate(df.itertuples(index=False), start=2):
        for c, val in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c, value=val)
            cell.font = NORMAL_FONT
            cell.border = BORDER
    for i, col in enumerate(df.columns, start=1):
        maxlen = max(len(str(col)), df[col].apply(lambda x: len(str(x))).max())
        ws.column_dimensions[get_column_letter(i)].width = min(max(maxlen + 2, 10), 22)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def _add_benchmark_sheet(wb, test_type, label, results_df):
    df = results_df.round(3)
    ws = wb.create_sheet(f"Benchmark_{test_type}")
    ws["A1"] = f"{label} strength ({test_type}) — algorithm benchmark, GroupKFold CV by mix_id"
    ws["A1"].font = Font(name=FONT, bold=True, size=11)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(len(df.columns), 1))

    for c, col in enumerate(df.columns, start=1):
        cell = ws.cell(row=3, column=c, value=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center")

    for r, row in enumerate(df.itertuples(index=False), start=4):
        for c, val in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c, value=val)
            cell.font = NORMAL_FONT
            cell.border = BORDER
            if r == 4:
                cell.fill = BEST_FILL

    for i, col in enumerate(df.columns, start=1):
        ws.column_dimensions[get_column_letter(i)].width = max(len(str(col)) + 2, 12)
    ws.freeze_panes = "A4"


LABELS = {"CC": "Compressive", "ST": "Splitting Tensile", "FB": "Flexural"}


def generate_report(df: pd.DataFrame, all_results: dict, data_path: str) -> Path:
    """
    df: the cleaned long-format dataframe actually used this run
    all_results: {test_type: results_dataframe} from run.py
    data_path: string/path of the input CSV used this run

    Returns the path to the generated .xlsx report.
    """
    run_number = _next_run_number()
    now = datetime.now()
    timestamp_str = now.strftime("%Y%m%d_%H%M%S")
    timestamp_display = now.strftime("%Y-%m-%d %H:%M:%S")

    counts_per_type = df["test_type"].value_counts().to_dict()

    wb = Workbook()
    _add_summary_sheet(
        wb, run_number, timestamp_display, data_path,
        n_rows=len(df), n_mixes=df["mix_id"].nunique(), counts_per_type=counts_per_type,
    )
    _add_data_sheet(wb, df)
    for tt, results_df in all_results.items():
        if results_df is not None and len(results_df) > 0:
            _add_benchmark_sheet(wb, tt, LABELS.get(tt, tt), results_df)

    out_path = REPORTS_DIR / f"run{run_number:03d}_{timestamp_str}.xlsx"
    wb.save(out_path)
    return out_path
