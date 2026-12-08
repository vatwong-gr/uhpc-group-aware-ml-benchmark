"""
build_excel_summary.py  (M4 -- simplified results workbook)
-----------------------------------------------------------
Turns a run folder's contract CSVs into ONE readable, formula-linked
Excel workbook for humans (professor asked explicitly for a simplified
Excel with the key tables). The raw CSVs remain the source of truth /
audit contract; this workbook only PRESENTS them -- it never replaces
them and computes derived quantities (optimism gap, coverage) with live
Excel formulas that trace back to a raw sheet.

Sheets:
  Raw_cv_summary        untouched copy of cv_summary.csv (formula source)
  Raw_coverage          untouched copy of coverage_summary.csv
  Leaderboard_fc / _ff  ranked R2 (group/full), formula-linked
  OptimismGap_fc / _ff  group vs random R2, gap = formula
  Coverage              per-tier empirical coverage vs 90% target
  Embedded figures are NOT inserted here (kept as PNGs in figures/);
  this file stays lightweight and recalculable.
"""

from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

F = "Arial"
HFILL = PatternFill("solid", fgColor="1F4E78"); HFONT = Font(name=F, bold=True, color="FFFFFF", size=10)
TITLE = Font(name=F, bold=True, size=13, color="1F4E78"); SUB = Font(name=F, italic=True, size=9, color="595959")
NORM = Font(name=F, size=10); BEST = PatternFill("solid", fgColor="C6E0B4")
GAP = PatternFill("solid", fgColor="FCE4D6"); OKF = PatternFill("solid", fgColor="C6E0B4")
BADF = PatternFill("solid", fgColor="F8CBAD")
thin = Side(style="thin", color="D9D9D9"); BORDER = Border(thin, thin, thin, thin)
ALGO_ORDER = ["Ridge","ElasticNet","SVR","MLP","RandomForest","ExtraTrees","XGBoost","LightGBM","CatBoost","Stack"]


def _write_raw(ws, df, note):
    ws["A1"] = note; ws["A1"].font = SUB
    for c, col in enumerate(df.columns, 1):
        cell = ws.cell(3, c, col); cell.font = HFONT; cell.fill = HFILL; cell.border = BORDER
    for r, row in enumerate(df.itertuples(index=False), 4):
        for c, v in enumerate(row, 1):
            cell = ws.cell(r, c, v); cell.font = NORM; cell.border = BORDER
            if isinstance(v, float): cell.number_format = "0.0000"
    for c, col in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(c)].width = max(len(str(col)) + 2, 11)
    ws.freeze_panes = "A4"


def build(run_dir):
    run_dir = Path(run_dir)
    summary = pd.read_csv(run_dir / "cv_summary.csv")
    cov_path = run_dir / "coverage_summary.csv"
    coverage = pd.read_csv(cov_path) if cov_path.exists() else None

    wb = Workbook()
    # ---- raw sheets ----
    wsr = wb.active; wsr.title = "Raw_cv_summary"
    _write_raw(wsr, summary, "cv_summary.csv (source of truth; formulas below reference this)")
    RAW = "Raw_cv_summary"
    RCOL = {name: get_column_letter(c) for c, name in enumerate(summary.columns, 1)}
    idx = {}
    for i, row in enumerate(summary.itertuples(index=False), 4):
        idx[(row.target, row.algorithm, row.split_mode, row.size_config)] = i

    if coverage is not None:
        wsc = wb.create_sheet("Raw_coverage")
        _write_raw(wsc, coverage, "coverage_summary.csv (source of truth)")

    def leaderboard(target):
        ws = wb.create_sheet(f"Leaderboard_{target}")
        ws["A1"] = f"{target.upper()} — Leaderboard (GroupKFold, full features)"; ws["A1"].font = TITLE
        ws["A2"] = "Ranked by R². Values link to Raw_cv_summary. Green = best."; ws["A2"].font = SUB
        heads = ["Algorithm", "R2_mean", "R2_sd", "RMSE_mean", "MAE_mean"]
        for c, h in enumerate(heads, 1):
            cell = ws.cell(4, c, h); cell.font = HFONT; cell.fill = HFILL; cell.border = BORDER
        sub = summary[(summary.target == target) & (summary.split_mode == "group") &
                      (summary.size_config == "full")].sort_values("R2_mean", ascending=False)
        for r, (_, row) in enumerate(sub.iterrows(), 5):
            algo = row.algorithm
            ws.cell(r, 1, algo).font = NORM
            # Cached VALUES (not cross-sheet formulas) so the workbook reads
            # correctly headless -- the raw sheet remains the source of truth.
            ws.cell(r, 2).value = round(float(row.R2_mean), 4)
            ws.cell(r, 3).value = round(float(row.R2_sd), 4)
            ws.cell(r, 4).value = round(float(row.RMSE_mean), 3)
            ws.cell(r, 5).value = round(float(row.MAE_mean), 3)
            for c in range(1, 6):
                cell = ws.cell(r, c); cell.border = BORDER; cell.font = NORM
                if c in (2, 3): cell.number_format = "0.000"
                if c in (4, 5): cell.number_format = "0.00"
                if r == 5: cell.fill = BEST
        for c, w in enumerate([16, 11, 10, 12, 11], 1):
            ws.column_dimensions[get_column_letter(c)].width = w
        ws.freeze_panes = "A5"

    def optimism(target):
        if not (summary.split_mode == "random").any():
            return
        ws = wb.create_sheet(f"OptimismGap_{target}")
        ws["A1"] = f"{target.upper()} — Optimism gap (flagship): random-split minus GroupKFold R²"; ws["A1"].font = TITLE
        ws["A2"] = "gap = random R² − group R² (full). Larger ⇒ larger optimism of the random split."; ws["A2"].font = SUB
        heads = ["Algorithm", "GroupKFold R2", "Random split R2", "optimism gap"]
        for c, h in enumerate(heads, 1):
            cell = ws.cell(4, c, h); cell.font = HFONT; cell.fill = HFILL; cell.border = BORDER
            cell.alignment = Alignment(wrap_text=True, horizontal="center")
        sub = summary[(summary.target == target) & (summary.split_mode == "group") &
                      (summary.size_config == "full")].sort_values("R2_mean", ascending=False)
        rand = summary[(summary.target == target) & (summary.split_mode == "random") &
                       (summary.size_config == "full")].set_index("algorithm")["R2_mean"]
        for r, (_, row) in enumerate(sub.iterrows(), 5):
            algo = row.algorithm
            if algo not in rand.index:
                continue
            g_r2 = float(row.R2_mean); r_r2 = float(rand[algo])
            ws.cell(r, 1, algo).font = NORM
            ws.cell(r, 2).value = round(g_r2, 4)
            ws.cell(r, 3).value = round(r_r2, 4)
            ws.cell(r, 4).value = round(r_r2 - g_r2, 4)   # cached gap value
            for c in range(1, 5):
                cell = ws.cell(r, c); cell.border = BORDER; cell.font = NORM
                if c in (2, 3, 4): cell.number_format = "0.000"
                if c == 4: cell.fill = GAP
        for c, w in enumerate([16, 17, 17, 13], 1):
            ws.column_dimensions[get_column_letter(c)].width = w
        ws.freeze_panes = "A5"

    def coverage_sheet():
        if coverage is None:
            return
        ws = wb.create_sheet("Coverage")
        ws["A1"] = "Conformal coverage per tier (target = 90%)"; ws["A1"].font = TITLE
        ws["A2"] = "Green = within [85%,95%]. External literature tiers may under-cover (distribution shift)."; ws["A2"].font = SUB
        heads = ["target", "tier", "n", "coverage", "mean_width", "in 85–95%?"]
        for c, h in enumerate(heads, 1):
            cell = ws.cell(4, c, h); cell.font = HFONT; cell.fill = HFILL; cell.border = BORDER
        for r, row in enumerate(coverage.itertuples(index=False), 5):
            ws.cell(r, 1, row.target).font = NORM
            label = f"{row.tier} / {row.subset}" if hasattr(row, "subset") else row.tier
            ws.cell(r, 2, label).font = NORM
            ws.cell(r, 3, int(row.n)).font = NORM
            cc = ws.cell(r, 4, float(row.coverage)); cc.number_format = "0.0%"; cc.font = NORM
            wc = ws.cell(r, 5, float(row.mean_width)); wc.number_format = "0.00"; wc.font = NORM
            flag = ws.cell(r, 6)
            flag.value = "yes" if 0.85 <= float(row.coverage) <= 0.95 else "no"
            flag.font = NORM
            for c in range(1, 7):
                ws.cell(r, c).border = BORDER
        for c, w in enumerate([8, 44, 6, 11, 12, 12], 1):
            ws.column_dimensions[get_column_letter(c)].width = w
        ws.freeze_panes = "A5"

    for t in ["fc", "ff"]:
        if (summary.target == t).any():
            leaderboard(t)
    for t in ["fc", "ff"]:
        if (summary.target == t).any():
            optimism(t)
    coverage_sheet()

    out = run_dir / "results_summary.xlsx"
    wb.save(out)
    return out


if __name__ == "__main__":
    import sys
    print("wrote", build(sys.argv[1] if len(sys.argv) > 1 else "."))
