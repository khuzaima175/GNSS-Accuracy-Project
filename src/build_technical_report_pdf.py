"""
build_technical_report_pdf.py

Generates the refined, reader-friendly, publication-grade Technical Report PDF
directly from verified pipeline metrics and diagnostic figures in results/.

Outputs:
  - deliverables/GNSS_Signal_Fusion_Technical_Report.pdf
  - GNSS_Signal_Fusion_Technical_Report.pdf
"""

import base64
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
DELIVERABLES_PDF = PROJECT_DIR / "deliverables" / "GNSS_Signal_Fusion_Technical_Report.pdf"
ROOT_PDF = PROJECT_DIR / "GNSS_Signal_Fusion_Technical_Report.pdf"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def img_data_uri(filename: str) -> str:
    path = RESULTS_DIR / filename
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def find_browser() -> str:
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError("Chrome/Edge headless browser not found for HTML-to-PDF rendering.")


def svg_3d_error_bars() -> str:
    """Clean horizontal bar chart showing 3D typical error (RMS) from raw GPS to v2.0."""
    items = [
        ("Raw GPS (L1 SPP)", 12.11, "#94A3B8", "Baseline"),
        ("BeiDou PPP-B2b", 3.98, "#64748B", "-67% vs. SPP"),
        ("Dual-Frequency L5", 2.32, "#475569", "-81% vs. SPP"),
        ("Stage 1 Physics Fusion", 2.11, "#1D6FA5", "-9% vs. L5 · Prod"),
        ("RTS Smoother (Offline)", 2.02, "#0E7C66", "-13% vs. L5 · Prod"),
        ("v2.0 Physics (3 s lag)", 1.84, "#0B5E4E", "-21% vs. L5 · R&D"),
    ]
    max_val = 12.5
    left = 152
    bar_max_w = 368
    row_h = 25
    top = 18
    rows = []
    for i, (label, val, color, note) in enumerate(items):
        y = top + i * row_h
        w = max(8, (val / max_val) * bar_max_w)
        font_w = "700" if i >= 3 else "500"
        text_fill = "#0F1F35" if i >= 3 else "#475569"
        rows.append(
            f'<text x="{left - 10}" y="{y + 13}" text-anchor="end" font-size="9.8" '
            f'font-weight="{font_w}" fill="{text_fill}">{label}</text>'
            f'<rect x="{left}" y="{y + 2}" width="{bar_max_w}" height="15" rx="3" fill="#EEF2F6"/>'
            f'<rect x="{left}" y="{y + 2}" width="{w:.1f}" height="15" rx="3" fill="{color}"/>'
            f'<text x="{left + w + 8}" y="{y + 13}" font-size="9.4" font-weight="700" fill="{text_fill}">'
            f'{val:.2f} m</text>'
            f'<text x="{left + bar_max_w + 62}" y="{y + 13}" font-size="8.6" font-weight="600" '
            f'fill="{color}">{note}</text>'
        )
    height = top + len(items) * row_h + 12
    return f"""
    <svg viewBox="0 0 700 {height}" width="100%" xmlns="http://www.w3.org/2000/svg"
         style="display:block; font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
      <text x="0" y="10" font-size="8.5" font-weight="700" letter-spacing="0.8" fill="#5B6B82">
        TYPICAL 3D POSITION ERROR (RMS, LOWER IS BETTER — n = 842 SNAPSHOTS)
      </text>
      {''.join(rows)}
    </svg>
    """


def svg_pipeline_diagram() -> str:
    """Clean 5-stage visual flow explaining the pipeline in plain English."""
    stages = [
        ("STEP 1", "Line Up Signals", "Matches all 3 streams to the exact same second &amp; adds speed/turn cues.", "Data Prep", "#F4F7FA", "#94A3B8", "#334155"),
        ("STEP 2", "Trust-Weighted Blend", "Gives steadier signals more vote. Cuts SPP 88% (10% vs. L5).", "Production", "#ECFDF5", "#0E7C66", "#065F46"),
        ("STEP 3", "AI Add-On (ML)", "Tested, but overfits new routes. Kept off by default behind a safety gate.", "Off by Default", "#FFFBEB", "#D97706", "#92400E"),
        ("STEP 4", "Motion Tracker", "Smooths jitter using car speed &amp; direction (6-state Kalman filter).", "Production", "#ECFDF5", "#0E7C66", "#065F46"),
        ("STEP 5", "Turn-Lag Cleaner", "Looks ahead to remove corner drift (full offline or 3-sec delay).", "Offline / 3 s", "#EFF6FF", "#1D6FA5", "#1E40AF"),
    ]
    box_w = 126
    gap = 17
    boxes = []
    for i, (step, title, desc, badge, bg, stroke, btext) in enumerate(stages):
        x = i * (box_w + gap)
        dash = ' stroke-dasharray="4,3"' if i == 2 else ""
        # wrap description manually cleanly via foreignObject for crisp typography
        boxes.append(
            f'<rect x="{x}" y="14" width="{box_w}" height="106" rx="8" fill="{bg}" '
            f'stroke="{stroke}" stroke-width="1.3"{dash}/>'
            f'<text x="{x + 10}" y="31" font-size="8" font-weight="700" letter-spacing="0.8" fill="{stroke}">{step}</text>'
            f'<text x="{x + 10}" y="47" font-size="10.2" font-weight="700" fill="#0F1F35">{title}</text>'
            f'<foreignObject x="{x + 10}" y="53" width="{box_w - 20}" height="42">'
            f'<div xmlns="http://www.w3.org/1999/xhtml" style="font-size:7.6px;line-height:1.32;color:#334155;'
            f'font-family:Segoe UI,Helvetica,Arial,sans-serif;">{desc}</div></foreignObject>'
            f'<rect x="{x + 10}" y="96" width="{box_w - 20}" height="16" rx="8" fill="#FFFFFF" stroke="{stroke}" stroke-width="0.7"/>'
            f'<text x="{x + box_w / 2}" y="107" text-anchor="middle" font-size="7.4" font-weight="700" fill="{btext}">{badge}</text>'
        )
        if i < len(stages) - 1:
            ax = x + box_w + 3
            boxes.append(
                f'<line x1="{ax}" y1="67" x2="{ax + gap - 8}" y2="67" stroke="#64748B" stroke-width="1.5"/>'
                f'<polygon points="{ax + gap - 9},63 {ax + gap - 2},67 {ax + gap - 9},71" fill="#64748B"/>'
            )
    total_w = 5 * box_w + 4 * gap
    return f"""
    <svg viewBox="0 0 {total_w} 130" width="100%" xmlns="http://www.w3.org/2000/svg"
         style="display:block; font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
      {''.join(boxes)}
    </svg>
    """


def svg_hv_comparison() -> str:
    """Grouped bar chart comparing Horizontal, Vertical, and 3D RMS (excluding SPP for clear scale)."""
    groups = [
        ("BeiDou B2b\n(single)", 1.97, 3.46, 3.98),
        ("Dual-Freq L5\n(single)", 1.41, 1.84, 2.32),
        ("Stage 1\n(Prod.)", 1.27, 1.69, 2.11),
        ("RTS Smoother\n(Offline)", 1.22, 1.62, 2.02),
        ("v2.0 Physics\n(3 s / R&D)", 1.18, 1.41, 1.84),
    ]
    max_v = 4.2
    x0 = 46
    plot_w = 626
    y0 = 18
    plot_h = 118
    grid = []
    for tick in [0, 1, 2, 3, 4]:
        gy = y0 + plot_h - (tick / max_v) * plot_h
        grid.append(
            f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + plot_w}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>'
            f'<text x="{x0 - 8}" y="{gy + 3:.1f}" text-anchor="end" font-size="8.5" fill="#64748B">{tick} m</text>'
        )
    gw = plot_w / len(groups)
    bw = 24
    gap_b = 5
    bars = []
    colors = ("#1D6FA5", "#0E7C66", "#0F1F35")
    for gi, (label, h, v, d3) in enumerate(groups):
        cx = x0 + gi * gw + gw / 2
        start_x = cx - (3 * bw + 2 * gap_b) / 2
        for bi, (val, col) in enumerate(zip((h, v, d3), colors)):
            bh = (val / max_v) * plot_h
            bx = start_x + bi * (bw + gap_b)
            by = y0 + plot_h - bh
            bars.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{col}"/>'
                f'<text x="{bx + bw/2:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-size="7.2" '
                f'font-weight="600" fill="#334155">{val:.2f}</text>'
            )
        l1, l2 = label.split("\n")
        bars.append(
            f'<text x="{cx:.1f}" y="{y0 + plot_h + 14}" text-anchor="middle" font-size="8.7" font-weight="700" fill="#0F1F35">{l1}</text>'
            f'<text x="{cx:.1f}" y="{y0 + plot_h + 25}" text-anchor="middle" font-size="7.8" fill="#64748B">{l2}</text>'
        )
    legend = (
        '<rect x="445" y="1" width="9" height="9" rx="2" fill="#1D6FA5"/>'
        '<text x="458" y="8.5" font-size="8.2" fill="#334155">Horizontal</text>'
        '<rect x="515" y="1" width="9" height="9" rx="2" fill="#0E7C66"/>'
        '<text x="528" y="8.5" font-size="8.2" fill="#334155">Vertical</text>'
        '<rect x="574" y="1" width="9" height="9" rx="2" fill="#0F1F35"/>'
        '<text x="587" y="8.5" font-size="8.2" fill="#334155">3D Total</text>'
    )
    return f"""
    <svg viewBox="0 0 690 152" width="100%" xmlns="http://www.w3.org/2000/svg"
         style="display:block; max-height:46mm; font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
      <text x="46" y="9" font-size="8.3" font-weight="700" letter-spacing="0.7" fill="#5B6B82">
        CORRECTED STREAM COMPARISON (RAW SPP AT 12.11 m OMITTED FOR SCALE)
      </text>
      {legend}
      {''.join(grid)}
      {''.join(bars)}
    </svg>
    """


def svg_ml_overfit_chart() -> str:
    """Visual showing the Round 1 ML blowup vs Stage 1 physics baseline."""
    rounds = [
        ("Round 1 (Held Out)", 0.769, 1.791, "+133% worse"),
        ("Pooled All 3 Drives", 1.686, 1.836, "+8.9% worse"),
    ]
    max_v = 2.1
    left = 132
    bar_w = 270
    y_offsets = (22, 62)
    parts = []
    for i, (lbl, base, ml, tag) in enumerate(rounds):
        y = y_offsets[i]
        wb = (base / max_v) * bar_w
        wm = (ml / max_v) * bar_w
        parts.append(
            f'<text x="{left - 10}" y="{y + 18}" text-anchor="end" font-size="9.3" font-weight="700" fill="#0F1F35">{lbl}</text>'
            f'<rect x="{left}" y="{y}" width="{wb:.1f}" height="14" rx="3" fill="#0E7C66"/>'
            f'<text x="{left + wb + 7}" y="{y + 10.5}" font-size="8.4" font-weight="700" fill="#065F46">{base:.3f} m (Stage 1 Physics)</text>'
            f'<rect x="{left}" y="{y + 18}" width="{wm:.1f}" height="14" rx="3" fill="#DC2626"/>'
            f'<text x="{left + wm + 7}" y="{y + 28.5}" font-size="8.4" font-weight="700" fill="#991B1B">{ml:.3f} m (ML) — {tag}</text>'
        )
    return f"""
    <svg viewBox="0 0 690 112" width="100%" xmlns="http://www.w3.org/2000/svg"
         style="display:block; max-height:30mm; font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
      <text x="0" y="12" font-size="8.4" font-weight="700" letter-spacing="0.8" fill="#5B6B82">
        VERTICAL ERROR (RMS) WHEN MACHINE LEARNING CANNOT MEMORIZE THE ROUTE
      </text>
      {''.join(parts)}
      <text x="132" y="109" font-size="7.6" fill="#64748B">
        Lower is better. Fair Leave-One-Drive-Out test (route-invariant LightGBM vertical model, n = 842).
      </text>
    </svg>
    """


def svg_lag_curve() -> str:
    """Clean SVG line chart showing 3D error vs look-ahead delay (combo_lag_curve.csv)."""
    pts = [
        ("0 s\n(Live)", 1.911),
        ("1 s", 1.866),
        ("2 s", 1.846),
        ("3 s\n(Target)", 1.843),
        ("5 s", 1.845),
        ("10 s", 1.845),
        ("20 s", 1.843),
        ("Full\nOffline", 1.842),
    ]
    min_y, max_y = 1.825, 1.925
    x0, y0, pw, ph = 42, 22, 250, 90
    xs = [x0 + i * (pw / (len(pts) - 1)) for i in range(len(pts))]
    ys = [y0 + ph - ((v - min_y) / (max_y - min_y)) * ph for _, v in pts]
    grid = []
    for tick in [1.84, 1.86, 1.88, 1.90, 1.92]:
        gy = y0 + ph - ((tick - min_y) / (max_y - min_y)) * ph
        grid.append(
            f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="0.8"/>'
            f'<text x="{x0-6}" y="{gy+3:.1f}" text-anchor="end" font-size="7.2" fill="#64748B">{tick:.2f}</text>'
        )
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"{xs[0]:.1f},{y0+ph} " + poly + f" {xs[-1]:.1f},{y0+ph}"
    dots = []
    for i, (x, y, (lbl, val)) in enumerate(zip(xs, ys, pts)):
        is_star = i == 3
        r = 4.4 if is_star else 2.8
        fill = "#0E7C66" if is_star else "#1D6FA5"
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#FFFFFF" stroke-width="1.2"/>')
        if is_star:
            dots.append(
                f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#065F46">{val:.3f} m</text>'
            )
        lines = lbl.split("\n")
        dots.append(f'<text x="{x:.1f}" y="{y0+ph+12}" text-anchor="middle" font-size="6.8" font-weight="{"700" if is_star else "500"}" fill="{"#065F46" if is_star else "#475569"}">{lines[0]}</text>')
        if len(lines) > 1:
            dots.append(f'<text x="{x:.1f}" y="{y0+ph+20}" text-anchor="middle" font-size="6.2" fill="#64748B">{lines[1]}</text>')
    return f"""
    <svg viewBox="0 0 308 142" width="100%" xmlns="http://www.w3.org/2000/svg"
         style="display:block; font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
      <text x="42" y="10" font-size="7.4" font-weight="700" letter-spacing="0.5" fill="#5B6B82">
        3D ERROR (m) BY LOOK-AHEAD DELAY
      </text>
      {''.join(grid)}
      <polygon points="{area}" fill="#1D6FA5" fill-opacity="0.09"/>
      <polyline points="{poly}" fill="none" stroke="#1D6FA5" stroke-width="2" stroke-linejoin="round"/>
      {''.join(dots)}
    </svg>
    """


def build_html() -> str:
    fig_rts = img_data_uri("rts_smoother_comparison.png")
    fig_zoom = img_data_uri("rts_trajectory_zoom_comparison.png")
    fig_forest = img_data_uri("statistical_significance_forest_plot.png")
    fig_nis = img_data_uri("filter_nis_consistency_plot.png")
    fig_uq = img_data_uri("uncertainty_coverage_calibration_plot.png")
    fig_var = img_data_uri("prediction_variance_collapse_plot.png")
    fig_20km = img_data_uri("20km_combined_rts_trajectories.png")
    fig_raim = img_data_uri("raim_gating_analysis.png")
    fig_outage = img_data_uri("stress_test_partial_outage_analysis.png")
    fig_tunnel = img_data_uri("tunnel_stress_test_analysis.png")

    chart_3d = svg_3d_error_bars()
    chart_pipeline = svg_pipeline_diagram()
    chart_hv = svg_hv_comparison()
    chart_ml = svg_ml_overfit_chart()
    chart_lag = svg_lag_curve()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GNSS Multi-Stream Signal Fusion — Technical Report</title>
<style>
  @page {{
    size: A4;
    margin: 17mm 16mm 16mm 16mm;
    @top-left {{
      content: "GNSS SIGNAL FUSION  ·  TECHNICAL REPORT";
      font-family: "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7pt;
      font-weight: 600;
      letter-spacing: 0.7px;
      color: #64748B;
      border-bottom: 0.5pt solid #DCE3EC;
      padding-bottom: 3pt;
      margin-bottom: 4pt;
    }}
    @top-right {{
      content: "Karachi Field Study  ·  NovAtel ProPak6";
      font-family: "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7pt;
      color: #94A3B8;
      border-bottom: 0.5pt solid #DCE3EC;
      padding-bottom: 3pt;
      margin-bottom: 4pt;
    }}
    @bottom-left {{
      content: "Verified against 2 cm Network RTK reference  ·  Reproducible open pipeline";
      font-family: "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 6.9pt;
      color: #94A3B8;
      border-top: 0.5pt solid #DCE3EC;
      padding-top: 4pt;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 7pt;
      font-weight: 600;
      color: #475569;
      border-top: 0.5pt solid #DCE3EC;
      padding-top: 4pt;
    }}
  }}
  @page :first {{
    margin-top: 13mm;
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
  }}

  * {{ box-sizing: border-box; }}

  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Helvetica, Arial, sans-serif;
    color: #273447;
    font-size: 9.4pt;
    line-height: 1.5;
    margin: 0;
    font-variant-numeric: tabular-nums;
  }}

  /* ---- Masthead (Page 1) ---- */
  .accent-bar {{
    height: 4px;
    background: linear-gradient(90deg, #0F1F35 0%, #1D6FA5 58%, #0E7C66 100%);
    border-radius: 2px;
    margin-bottom: 18px;
  }}
  .eyebrow {{
    font-size: 7.6pt;
    font-weight: 700;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #1D6FA5;
    margin-bottom: 7px;
  }}
  h1.title {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 24.5pt;
    line-height: 1.15;
    font-weight: 700;
    color: #0F1F35;
    margin: 0 0 9px 0;
    letter-spacing: -0.3px;
  }}
  .subtitle {{
    font-size: 11pt;
    line-height: 1.45;
    color: #475569;
    margin: 0 0 14px 0;
    max-width: 96%;
  }}
  .meta-strip {{
    display: flex;
    flex-wrap: nowrap;
    justify-content: space-between;
    gap: 10px;
    font-size: 7.55pt;
    color: #5B6B82;
    padding: 8px 0;
    border-top: 1px solid #DCE3EC;
    border-bottom: 1px solid #DCE3EC;
    margin-bottom: 16px;
    white-space: nowrap;
  }}
  .meta-strip strong {{ color: #0F1F35; }}

  /* ---- Headings ---- */
  .sec-kicker {{
    font-size: 7.2pt;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #1D6FA5;
    margin: 0 0 2px 0;
  }}
  h2 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 15.5pt;
    line-height: 1.22;
    color: #0F1F35;
    margin: 0 0 8px 0;
    padding-bottom: 6px;
    border-bottom: 1.5px solid #DCE3EC;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 9.8pt;
    font-weight: 700;
    color: #0F1F35;
    margin: 12px 0 5px 0;
    break-after: avoid;
  }}
  .lead {{
    font-size: 9.9pt;
    line-height: 1.52;
    color: #334155;
    margin: 0 0 12px 0;
  }}
  p {{ margin: 0 0 8px 0; }}
  ul, ol {{ margin: 0 0 8px 0; padding-left: 17px; }}
  li {{ margin-bottom: 4px; }}

  /* ---- KPI Grid ---- */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 11px;
    margin: 14px 0 16px 0;
    break-inside: avoid;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #DCE3EC;
    border-top: 3px solid #1D6FA5;
    border-radius: 6px;
    padding: 12px 10px 10px 10px;
  }}
  .kpi.emerald {{ border-top-color: #0E7C66; }}
  .kpi.navy {{ border-top-color: #0F1F35; }}
  .kpi.slate {{ border-top-color: #475569; }}
  .kpi .val {{
    font-size: 17pt;
    font-weight: 800;
    color: #0F1F35;
    line-height: 1.1;
    margin-bottom: 3px;
  }}
  .kpi .lbl {{
    font-size: 6.9pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #475569;
    margin-bottom: 2px;
  }}
  .kpi .note {{
    font-size: 7.4pt;
    color: #64748B;
    line-height: 1.3;
  }}

  /* ---- Callouts ---- */
  .callout {{
    background: #F4F7FA;
    border-left: 3.5px solid #1D6FA5;
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    margin: 10px 0 14px 0;
    font-size: 9pt;
    line-height: 1.48;
    break-inside: avoid;
  }}
  .callout.green {{
    background: #F0FAF7;
    border-left-color: #0E7C66;
  }}
  .callout.amber {{
    background: #FFFBEB;
    border-left-color: #B45309;
  }}
  .callout .c-title {{
    font-size: 7.4pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: #0F1F35;
    margin-bottom: 3px;
  }}

  /* ---- Panel / Card ---- */
  .panel {{
    border: 1px solid #DCE3EC;
    border-radius: 7px;
    background: #FFFFFF;
    padding: 12px 14px;
    margin: 10px 0 12px 0;
    break-inside: avoid;
  }}
  .panel.soft {{
    background: #F8FAFC;
  }}

  /* ---- Grids ---- */
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 13px;
    margin: 8px 0 11px 0;
    break-inside: avoid;
  }}
  .three-col {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 8px 0 12px 0;
    break-inside: avoid;
  }}
  .mini-card {{
    background: #F8FAFC;
    border: 1px solid #DCE3EC;
    border-radius: 6px;
    padding: 9px 11px;
    font-size: 8.3pt;
    line-height: 1.42;
    break-inside: avoid;
  }}
  .mini-card .mc-title {{
    font-weight: 700;
    color: #0F1F35;
    font-size: 8.7pt;
    margin-bottom: 3px;
  }}
  .mini-card.accent-green {{ border-top: 2.5px solid #0E7C66; }}
  .mini-card.accent-blue {{ border-top: 2.5px solid #1D6FA5; }}
  .mini-card.accent-amber {{ border-top: 2.5px solid #B45309; }}

  /* ---- Tables ---- */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 10px 0;
    font-size: 8.3pt;
    break-inside: avoid;
  }}
  th {{
    background: #F1F5F9;
    color: #0F1F35;
    text-align: left;
    padding: 6.5px 8px;
    font-weight: 700;
    font-size: 7.4pt;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    border-top: 1.2px solid #0F1F35;
    border-bottom: 1px solid #CBD5E1;
  }}
  td {{
    padding: 6px 8px;
    border-bottom: 0.7px solid #E2E8F0;
    vertical-align: top;
    line-height: 1.38;
  }}
  td.num, th.num {{
    text-align: right;
    white-space: nowrap;
  }}
  tr.zebra td {{ background: #FAFBFD; }}
  tr.hl-green td {{ background: #F0FAF7; font-weight: 600; color: #0F1F35; }}
  tr.hl-blue td {{ background: #F0F7FC; font-weight: 600; color: #0F1F35; }}
  tr.hl-red td {{ background: #FEF2F2; }}

  /* ---- Badges ---- */
  .badge {{
    display: inline-block;
    padding: 1.5px 6px;
    border-radius: 999px;
    font-size: 6.7pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.3px;
    white-space: nowrap;
  }}
  .b-prod {{ background: #D1FAE5; color: #065F46; }}
  .b-rd {{ background: #DBEAFE; color: #1E40AF; }}
  .b-exp {{ background: #FEF3C7; color: #92400E; }}
  .b-fail {{ background: #FEE2E2; color: #991B1B; }}
  .b-base {{ background: #E2E8F0; color: #334155; }}

  /* ---- Figures ---- */
  .fig-block {{
    border: 1px solid #DCE3EC;
    border-radius: 7px;
    padding: 8px 9px 7px 9px;
    background: #FFFFFF;
    margin: 9px 0 13px 0;
    break-inside: avoid;
  }}
  .fig-block img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
  }}
  .fig-cap {{
    font-size: 8.1pt;
    line-height: 1.4;
    color: #475569;
    margin-top: 6px;
    padding-top: 5px;
    border-top: 0.6px solid #E2E8F0;
  }}
  .fig-cap strong {{ color: #0F1F35; }}

  .fig-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 11px;
    margin: 8px 0 10px 0;
    break-inside: avoid;
  }}
  .fig-pair .fig-block {{
    margin: 0;
    padding: 6px 7px;
  }}

  /* ---- Equations (Appendix) ---- */
  .eq-card {{
    background: #F8FAFC;
    border: 1px solid #DCE3EC;
    border-radius: 6px;
    padding: 8px 11px;
    break-inside: avoid;
  }}
  .eq-card .eq-lbl {{
    font-size: 7pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #1D6FA5;
    margin-bottom: 3px;
  }}
  .eq-card .eq-math {{
    font-family: Cambria, "Cambria Math", Georgia, serif;
    font-size: 9.2pt;
    color: #0F1F35;
    margin-bottom: 3px;
  }}
  .eq-card .eq-plain {{
    font-size: 7.7pt;
    color: #5B6B82;
    line-height: 1.35;
  }}

  /* ---- Code ---- */
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.8pt;
    background: #F1F5F9;
    color: #0F1F35;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  pre.cmd-box {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 6.95pt;
    line-height: 1.55;
    background: #F4F7FA;
    border: 1px solid #DCE3EC;
    border-left: 3px solid #0F1F35;
    border-radius: 0 6px 6px 0;
    padding: 8px 11px;
    color: #0F1F35;
    margin: 5px 0 7px 0;
    white-space: pre;
    overflow: hidden;
  }}
  pre.cmd-box .cmt {{ color: #64748B; }}

  /* ---- Glossary ---- */
  .glossary-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px 14px;
    font-size: 7.8pt;
    line-height: 1.36;
  }}
  .gloss-item {{
    padding: 3.5px 0;
    border-bottom: 0.5px dotted #CBD5E1;
  }}
  .gloss-item strong {{ color: #0F1F35; }}

  /* ---- Quick TOC ---- */
  .toc-list {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px 18px;
    font-size: 8.3pt;
    margin: 4px 0 0 0;
  }}
  .toc-item {{
    display: flex;
    justify-content: space-between;
    padding: 3px 0;
    border-bottom: 0.5px dotted #CBD5E1;
    color: #334155;
  }}
  .toc-item span.pg {{
    font-weight: 700;
    color: #1D6FA5;
    margin-left: 8px;
  }}

  .small-note {{
    font-size: 7.8pt;
    line-height: 1.4;
    color: #5B6B82;
    margin: 3px 0 8px 0;
  }}
  .page-break {{ page-break-before: always; }}
  .stat-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 8px 0 11px 0;
    break-inside: avoid;
  }}
  .stat-pill {{
    background: #F4F7FA;
    border: 1px solid #DCE3EC;
    border-radius: 6px;
    padding: 8px 10px;
    text-align: center;
  }}
  .stat-pill .sv {{
    font-size: 12.5pt;
    font-weight: 800;
    color: #0F1F35;
  }}
  .stat-pill .sl {{
    font-size: 7.3pt;
    color: #5B6B82;
    line-height: 1.28;
    margin-top: 2px;
  }}
  .fix-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin: 8px 0 0 0;
  }}
  .fix-card {{
    background: #F8FAFC;
    border: 1px solid #DCE3EC;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 8pt;
    line-height: 1.38;
  }}
  .fix-card .num-tag {{
    display: inline-block;
    width: 17px;
    height: 17px;
    line-height: 17px;
    text-align: center;
    border-radius: 50%;
    background: #0F1F35;
    color: #FFFFFF;
    font-size: 7.3pt;
    font-weight: 700;
    margin-right: 5px;
  }}
  .fix-card strong {{ color: #0F1F35; font-size: 8.2pt; }}
  .fix-card.wide {{ grid-column: span 2; }}
  .checklist {{
    margin: 4px 0 0 0;
    padding-left: 17px;
    font-size: 8.2pt;
    line-height: 1.44;
  }}
  .checklist li {{ margin-bottom: 3.5px; }}
  .page-tight {{ font-size: 8.75pt; line-height: 1.4; }}
  .page-tight h3 {{ margin: 8px 0 3px 0; font-size: 9.2pt; }}
  .page-tight .lead {{ font-size: 9.2pt; line-height: 1.42; margin-bottom: 8px; }}
  .page-tight td {{ padding: 4px 6.5px; }}
  .page-tight th {{ padding: 5px 6.5px; }}
  .page-tight .panel {{ padding: 8px 11px; margin: 7px 0 8px 0; }}
  .page-tight .mini-card {{ padding: 7px 9px; font-size: 7.8pt; line-height: 1.36; }}
  .page-tight .fix-card {{ padding: 6.5px 8.5px; font-size: 7.5pt; line-height: 1.33; }}
  .page-tight .callout {{ padding: 7px 11px; margin: 7px 0 6px 0; font-size: 8.2pt; line-height: 1.4; }}
  .page-tight .small-note {{ font-size: 7.3pt; line-height: 1.33; margin: 2px 0 6px 0; }}
  .page-tight .fig-block {{ padding: 5px 7px; margin: 6px 0 8px 0; }}
  .page-tight .fig-cap {{ font-size: 7.6pt; line-height: 1.34; margin-top: 4px; padding-top: 4px; }}
  .page-tight .glossary-grid {{ gap: 3px 13px; font-size: 7.45pt; line-height: 1.32; }}
  .page-tight .gloss-item {{ padding: 2.5px 0; }}
  .nowrap {{ white-space: nowrap; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER & EXECUTIVE SUMMARY ==================== -->
<div class="accent-bar"></div>
<div class="eyebrow">Audited Technical Report &amp; Plain-English Project Guide</div>
<h1 class="title">Multi-Stream GNSS Positioning:<br/>An Audited Fusion Pipeline</h1>
<p class="subtitle">
  Combining three post-processed receiver solutions with textbook physics reduces horizontal error
  <strong>8.6&times; vs. basic single-frequency GPS</strong> (10.89 m &rarr; 1.265 m) and
  <strong>10.2% vs. the best single stream</strong> (Dual-Frequency L5 at 1.409 m) —
  verified with strict out-of-drive auditing and zero overfitting AI.
</p>

<div class="meta-strip">
  <span><strong>Location:</strong> Karachi, Pakistan</span>
  <span><strong>Receiver:</strong> NovAtel ProPak6 (1 Hz, no IMU)</span>
  <span><strong>Truth:</strong> ~2 cm Network RTK</span>
  <span><strong>Data:</strong> 2,493 snapshots (842 labeled + 1,651 blind)</span>
</div>

<div class="callout green">
  <div class="c-title">The Bottom Line</div>
  Most of the headline jump over raw GPS (<strong>&minus;88.4% / 8.6&times;</strong>) comes from using a
  dual-frequency <strong>L5</strong> receiver with <strong>BeiDou PPP-B2b</strong> corrections; adding
  Stage 1 physics fusion cuts error a further <strong>10.2% horizontally / 9.1% in 3D vs. L5 alone</strong>
  (to <strong>1.265 m H</strong>, or <strong>1.218–1.237 m</strong> after turn-lag smoothing). We tested
  12 ML models fairly, caught severe overfitting, and turned AI off by default. A pure-physics upgrade
  (<strong>v2.0</strong>, R&amp;D) reaches <strong>1.180 m H / 1.413 m V / 1.841 m 3D</strong> with a
  3-second delay (9.2&times; vs. SPP, &minus;16.3% H vs. L5), pending one fresh drive before promotion.
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">Production Horizontal</div>
    <div class="val">1.265 m</div>
    <div class="note">8.6&times; vs. SPP &middot; &minus;10.2% vs. L5</div>
  </div>
  <div class="kpi emerald">
    <div class="lbl">Turn-Smoothed Offline</div>
    <div class="val">1.218 m</div>
    <div class="note">8.9&times; vs. SPP &middot; &minus;13.6% vs. L5 (RTS)</div>
  </div>
  <div class="kpi navy">
    <div class="lbl">v2.0 Physics (R&amp;D)</div>
    <div class="val">1.180 m</div>
    <div class="note">1.841 m 3D &middot; 9.2&times; vs. SPP &middot; &minus;16.3% H vs. L5</div>
  </div>
  <div class="kpi slate">
    <div class="lbl">Compute Cost</div>
    <div class="val">0.22 ms</div>
    <div class="note">Per 1-sec reading (&lt;0.03% of one CPU)</div>
  </div>
</div>

<div class="panel soft">
  {chart_3d}
</div>

<div class="two-col" style="margin-top: 14px;">
  <div class="panel" style="margin:0;">
    <h3 style="margin-top:0;">Study Snapshot</h3>
    <table style="margin:2px 0 0 0; font-size:8.1pt;">
      <tr><td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0;"><strong>Labeled drives</strong></td>
          <td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0; text-align:right;">3 rounds (842 sec, ~14 min)</td></tr>
      <tr><td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0;"><strong>Blind field drives</strong></td>
          <td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0; text-align:right;">2 loops (1,651 sec, ~4.7 km)</td></tr>
      <tr><td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0;"><strong>Fair test method</strong></td>
          <td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0; text-align:right;">Leave-One-Drive-Out (LODO)</td></tr>
      <tr><td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0;"><strong>Memory footprint</strong></td>
          <td style="padding:4px 0; border-bottom:0.5px solid #E2E8F0; text-align:right;">&lt;42 MB RAM, single thread</td></tr>
      <tr><td style="padding:4px 0; border:none;"><strong>Automated checks</strong></td>
          <td style="padding:4px 0; border:none; text-align:right;">27 passing unit &amp; integration tests</td></tr>
    </table>
  </div>
  <div class="panel" style="margin:0;">
    <h3 style="margin-top:0;">What’s Inside</h3>
    <div class="toc-list" style="grid-template-columns:1fr;">
      <div class="toc-item"><span>1. How the System Works (Plain English)</span><span class="pg">p. 2</span></div>
      <div class="toc-item"><span>2. Accuracy Results &amp; Turn Visuals</span><span class="pg">p. 3–4</span></div>
      <div class="toc-item"><span>3. Why We Turned Off AI &amp; 5-Check Audit</span><span class="pg">p. 5–6</span></div>
      <div class="toc-item"><span>4. v2.0 Pure-Physics Upgrade</span><span class="pg">p. 7</span></div>
      <div class="toc-item"><span>5. Blind Drives, Dropouts &amp; Tunnels</span><span class="pg">p. 8–9</span></div>
      <div class="toc-item"><span>6. Deployment, Roadmap &amp; Reference</span><span class="pg">p. 10–11</span></div>
    </div>
  </div>
</div>

<!-- ==================== PAGE 2: HOW THE SYSTEM WORKS ==================== -->
<div class="page-break"></div>
<div class="page-tight">

<div class="sec-kicker">Section 1 · System Overview</div>
<h2>How the Positioning Engine Works</h2>
<p class="lead">
  Think of the system like asking <strong>three witnesses</strong> where a car is every second —
  each with different strengths and blind spots — weighing their votes by reliability, and then
  smoothing out jitter using the basic physics of how a real car moves.
</p>

<div class="panel soft" style="padding: 13px 12px 10px 12px;">
  <div style="font-size:7.6pt; font-weight:700; letter-spacing:0.8px; text-transform:uppercase; color:#5B6B82; margin-bottom:6px;">
    End-to-End Pipeline — From Raw Satellite Logs to Final Car Position
  </div>
  {chart_pipeline}
  <p class="small-note" style="margin: 5px 0 0 0;">
    <strong>Green boxes</strong> run by default in production. The <strong>amber dashed box</strong> (AI residual model)
    stays bypassed unless someone explicitly turns it on with an extra safety check. No training labels or map memorization are needed in production.
  </p>
</div>

<h3>The Three Input Signals (Plus Survey-Grade Truth)</h3>
<p style="font-size:8.9pt;">
  All four data streams were recorded simultaneously once per second (<strong>1 Hz</strong>) by a roof-mounted
  <strong>NovAtel ProPak6</strong> receiver during real city driving in Karachi. Each 1-second snapshot is called an <strong>epoch</strong>.
</p>
<table>
  <thead>
    <tr>
      <th style="width:20%;">Signal Stream</th>
      <th style="width:25%;">What It Is</th>
      <th class="num" style="width:16%;">Horiz. Error</th>
      <th class="num" style="width:14%;">Vert. Error</th>
      <th style="width:25%;">Strength &amp; Weakness</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Basic GPS (SPP)</strong></td>
      <td>Standard single-frequency satellite positioning</td>
      <td class="num">10.89 m</td>
      <td class="num">5.29 m</td>
      <td>Always available, but badly distorted by atmosphere &amp; reflections.</td>
    </tr>
    <tr class="zebra">
      <td><strong>BeiDou PPP-B2b</strong></td>
      <td>Free orbit &amp; clock corrections from geostationary satellites</td>
      <td class="num">1.97 m</td>
      <td class="num">3.46 m</td>
      <td>Sub-meter when settled, but spikes sharply while re-locking (Round 3).</td>
    </tr>
    <tr>
      <td><strong>Dual-Frequency L5</strong></td>
      <td>Hardware L1 + L5 combination that cancels atmospheric delay</td>
      <td class="num">1.41 m</td>
      <td class="num">1.84 m</td>
      <td>Steadiest single stream; still limited by ~0.85–1.9 m ground reflections.</td>
    </tr>
    <tr class="hl-green">
      <td class="nowrap"><strong>Network RTK</strong> <span class="badge b-base" style="margin-left:3px;">Truth</span></td>
      <td>Survey-grade carrier-phase ground reference</td>
      <td class="num">~0.02 m</td>
      <td class="num">~0.02 m</td>
      <td>Used <strong>only to score accuracy</strong> — never fed into the engine at runtime.</td>
    </tr>
  </tbody>
</table>

<h3>Why Simple Physics Works So Well</h3>
<div class="two-col">
  <div class="mini-card accent-green">
    <div class="mc-title">Step 2: Trust-Weighted Blend (Stage 1)</div>
    Instead of averaging all three streams equally, the engine gives every stream a vote proportional
    to <em>1 / (estimated error)&sup2;</em>. When L5 is calm and SPP is noisy, L5 carries most of the
    weight — cutting error <strong>10.2% vs. L5 alone</strong> (88.4% vs. SPP). <em>Caveat:</em> this
    assumes independent errors; shared antenna and multipath mean real gains are smaller than ideal theory.
  </div>
  <div class="mini-card accent-blue">
    <div class="mc-title">Steps 4 &amp; 5: Motion Smoothing (KF &amp; RTS)</div>
    A car cannot teleport sideways in one second. A <strong>Kalman filter</strong> tracks position and
    speed together to filter sudden jumps. An <strong>RTS smoother</strong> makes a second pass backward
    in time (offline or with a 3-second buffer) so sharp 90&deg; turns stay tight instead of lagging behind.
  </div>
</div>

<h3>Five Data-Quality Bugs Fixed Before Any Testing</h3>
<p style="font-size:8.6pt; color:#475569; margin-bottom:5px;">
  Real field logs are messy. Before comparing any algorithms, parsing the raw receiver files uncovered and fixed five silent issues that would otherwise corrupt accuracy measurements:
</p>
<div class="fix-grid">
  <div class="fix-card">
    <span class="num-tag">1</span><strong>~40 m Altitude Offset</strong><br/>
    One log measured height above sea level while another used the Earth ellipsoid. Converted both to the same standard.
  </div>
  <div class="fix-card">
    <span class="num-tag">2</span><strong>Sub-Second Time Drift</strong><br/>
    Fixed a rounding bug that silently clipped fractions of a second when matching timestamps across streams.
  </div>
  <div class="fix-card">
    <span class="num-tag">3</span><strong>Reference Dropouts</strong><br/>
    Removed brief 1-second moments where the RTK ground truth lost its lock, eliminating fake 60+ m error spikes.
  </div>
  <div class="fix-card">
    <span class="num-tag">4</span><strong>Phantom Zero Fixes</strong><br/>
    Purged corrupt blank/North-Pole records that created impossible 7,000+ km jumps in early raw exports.
  </div>
  <div class="fix-card wide">
    <span class="num-tag">5</span><strong>Recovered Missing File Dates &amp; Extensionless Logs</strong><br/>
    Restored calendar dates from raw filenames and updated batch loading so extensionless SPP files weren’t quietly skipped — preserving every valid synchronized snapshot (<strong>n = 842</strong> labeled epochs across 3 drives).
  </div>
</div>
</div>

<!-- ==================== PAGE 3: ACCURACY RESULTS ==================== -->
<div class="page-break"></div>
<div class="page-tight">

<div class="sec-kicker">Section 2 · Performance Benchmarks</div>
<h2>Real-World Accuracy Results</h2>
<p class="lead">
  Across all three labeled drives (<strong>842 synchronized 1-second snapshots</strong>), combining
  streams with pure physics edges past the best single receiver (L5: 1.41 m H / 2.32 m 3D) by
  <strong>10–16% horizontally</strong> and <strong>9–21% in 3D</strong> — and cuts basic SPP by 83–85%.
</p>

<div class="panel soft" style="padding: 11px 14px 8px 14px;">
  {chart_hv}
</div>

<h3>Master Accuracy Leaderboard (All 3 Labeled Drives Pooled, n = 842)</h3>
<p class="small-note" style="margin-top:-2px;">
  <strong>How to read RMS:</strong> Root Mean Square (RMS) is the typical error size, giving extra weight to large spikes — a tough, honest measure of safety. <em>Horiz. Mean</em> is the simple average error.
</p>
<table>
  <thead>
    <tr>
      <th style="width:33%;">Method</th>
      <th style="width:15%;">Status</th>
      <th class="num" style="width:11%;">Horiz. Mean</th>
      <th class="num" style="width:11%;">Horiz. RMS</th>
      <th class="num" style="width:10%;">Vert. RMS</th>
      <th class="num" style="width:10%;">3D RMS</th>
      <th class="num" style="width:10%;">3D Cut</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Raw Basic GPS (L1 SPP)</td>
      <td><span class="badge b-base">Baseline</span></td>
      <td class="num">10.79 m</td><td class="num">10.89 m</td><td class="num">5.29 m</td><td class="num">12.11 m</td><td class="num">—</td>
    </tr>
    <tr class="zebra">
      <td>Raw BeiDou PPP-B2b</td>
      <td><span class="badge b-base">Stream</span></td>
      <td class="num">1.27 m</td><td class="num">1.97 m</td><td class="num">3.46 m</td><td class="num">3.98 m</td><td class="num">67.1%</td>
    </tr>
    <tr>
      <td>Raw Dual-Frequency L5</td>
      <td><span class="badge b-base">Stream</span></td>
      <td class="num">0.94 m</td><td class="num">1.41 m</td><td class="num">1.84 m</td><td class="num">2.32 m</td><td class="num">80.9%</td>
    </tr>
    <tr class="hl-green">
      <td>Stage 1: Trust-Weighted Physics</td>
      <td><span class="badge b-prod">Production</span></td>
      <td class="num">0.85 m</td><td class="num">1.265 m</td><td class="num">1.686 m</td><td class="num">2.107 m</td><td class="num">82.6%</td>
    </tr>
    <tr class="hl-green">
      <td>Stage 3: Forward Kalman Filter</td>
      <td><span class="badge b-prod">Production</span></td>
      <td class="num">0.85 m</td><td class="num">1.259 m</td><td class="num">1.679 m</td><td class="num">2.099 m</td><td class="num">82.7%</td>
    </tr>
    <tr class="hl-green">
      <td>RTS Smoother (Backward Pass)*</td>
      <td><span class="badge b-prod">Prod Offline</span></td>
      <td class="num">0.82 m</td><td class="num">1.218 m</td><td class="num">1.617 m</td><td class="num">2.024 m</td><td class="num">83.3%</td>
    </tr>
    <tr class="hl-blue">
      <td>v2.0 Adaptive Physics (3 s / Full)†</td>
      <td><span class="badge b-rd">v2.0 R&amp;D</span></td>
      <td class="num">—</td><td class="num">1.180 m</td><td class="num">1.413 m</td><td class="num">1.841 m</td><td class="num">84.8%</td>
    </tr>
    <tr>
      <td>9-State Bias-Tracking RTS</td>
      <td><span class="badge b-rd">R&amp;D</span></td>
      <td class="num">0.78 m</td><td class="num">1.132 m</td><td class="num">1.460 m</td><td class="num">1.848 m</td><td class="num">84.7%</td>
    </tr>
    <tr class="zebra">
      <td>Stage 2: XGBoost Vertical ML‡</td>
      <td><span class="badge b-exp">Experimental</span></td>
      <td class="num">(Stage 1)</td><td class="num">(Stage 1)</td><td class="num">1.326 m</td><td class="num">1.833 m</td><td class="num">Route-dep.</td>
    </tr>
    <tr>
      <td>Stage 2: LightGBM Vertical ML‡</td>
      <td><span class="badge b-exp">Experimental</span></td>
      <td class="num">(Stage 1)</td><td class="num">(Stage 1)</td><td class="num">1.292 m</td><td class="num">1.808 m</td><td class="num">Route-dep.</td>
    </tr>
  </tbody>
</table>
<p class="small-note">
  *<strong>Reconciling RTS baselines (1.218 / 1.235 / 1.237 m):</strong> <code>verify_step3_lodo_cv.py</code> reports <strong>1.218 m</strong> (per-epoch variances, n=842); <code>evaluate_rts_smoother.py</code> / Figure 1 plot <strong>1.235 m</strong> (fallback variance, n=848); v2 &amp; Tier-1 audits use <strong>1.237 m</strong> (<code>baseline_rts6</code>, n=842).<br/>
  †v2.0 achieves <strong>1.181 m H</strong> (3 s lag) and <strong>1.180 m H</strong> (offline): <strong>&minus;5.7 cm</strong> vs. <code>baseline_rts6</code> (1.237 m), or <strong>&minus;3.8 cm</strong> vs. per-epoch RTS (1.218 m). Pending one fresh drive (Section 4).<br/>
  ‡ML numbers reflect route-dependent vertical inputs; when forced to generalize without route coordinates, LightGBM degraded by +15.0 cm (Section 3).
</p>

<h3>Clear Sky vs. Difficult Conditions: Drive-by-Drive Breakdown</h3>
<p style="font-size:8.6pt; color:#475569; margin-bottom:4px;">
  Round 3 is only <strong>29.5% of epochs</strong> (248/842) but drives <strong>65.3% of RTS6 squared horizontal error</strong> and <strong>83.5% of vertical</strong> (61.9% / 81.0% after v2.0). On clean R1 &amp; R2, v2.0 matches RTS horizontally.
</p>
<table>
  <thead>
    <tr>
      <th style="width:27%;">Drive &amp; Sky Condition</th>
      <th class="num" style="width:19%;">Stage 1 Physics<br/><span style="font-weight:400;text-transform:none;">H / V / 3D (m)</span></th>
      <th class="num" style="width:19%;">6-State RTS<br/><span style="font-weight:400;text-transform:none;">H / V / 3D (m)</span></th>
      <th class="num" style="width:20%;">v2.0 Physics (Full)<br/><span style="font-weight:400;text-transform:none;">H / V / 3D (m)</span></th>
      <th class="num" style="width:15%;">Softly Flagged<br/><span style="font-weight:400;text-transform:none;">L5 / B2b</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Round 1</strong> · 228 s · Clear sky</td>
      <td class="num">0.923 / 0.769 / 1.201</td>
      <td class="num">0.910 / 0.740 / 1.173</td>
      <td class="num"><strong>0.911 / 0.637 / 1.112</strong></td>
      <td class="num">5.3% / 14.5%</td>
    </tr>
    <tr class="zebra">
      <td><strong>Round 2</strong> · 366 s · Best sky</td>
      <td class="num">0.856 / 0.849 / 1.206</td>
      <td class="num">0.840 / 0.828 / 1.180</td>
      <td class="num"><strong>0.839 / 0.788 / 1.151</strong></td>
      <td class="num">1.9% / 1.1%</td>
    </tr>
    <tr>
      <td><strong>Round 3</strong> · 248 s · B2b settling</td>
      <td class="num">1.888 / 2.835 / 3.406</td>
      <td class="num">1.842 / 2.768 / 3.325</td>
      <td class="num"><strong>1.711 / 2.343 / 2.902</strong></td>
      <td class="num">31.6% / 35.2%</td>
    </tr>
    <tr class="hl-blue">
      <td><strong>All 3 Drives Pooled</strong> · 842 s</td>
      <td class="num">1.265 / 1.686 / 2.107</td>
      <td class="num">1.237 / 1.644 / 2.058</td>
      <td class="num">1.180 / 1.413 / 1.841</td>
      <td class="num">Adapts cleanly</td>
    </tr>
  </tbody>
</table>
</div>

<!-- ==================== PAGE 4: TRAJECTORY VISUALS ==================== -->
<div class="page-break"></div>

<div class="sec-kicker">Section 2 · Visual Evidence</div>
<h2>Seeing the Improvement on the Road</h2>
<p class="lead">
  Summary numbers tell part of the story. These two charts show the error distribution across all
  842 snapshots and zoom into a real 90&deg; turn to show why backward smoothing beats a forward-only filter.
</p>

<div class="fig-block" style="margin-top: 12px;">
  <img src="{fig_rts}" alt="Pooled RMS comparison and cumulative error curve" />
  <div class="fig-cap">
    <strong>Figure 1 — Overall Accuracy &amp; Error Distribution (n = 848 fallback-variance run: 1.262 m &rarr; 1.235 m).</strong>
    <em>Left:</em> Pooled Horizontal, Vertical, and 3D RMS error — RTS is lowest across all three bars.
    <em>Right:</em> Cumulative Distribution Function (CDF): curves closer to the top-left are better. Verified coverage: <strong>~72% within 1.0 m</strong> (RTS 71.6%, Stage 1 71.3%), <strong>~77% within 1.2 m</strong> (RTS 77.0%), <strong>~84% within 1.5 m</strong>, and <strong>~93% within 2.0 m</strong>.
  </div>
</div>

<div class="fig-block" style="margin-top: 14px;">
  <img src="{fig_zoom}" alt="Round 2 90-degree turn zoom comparing Kalman and RTS smoother" />
  <div class="fig-cap">
    <strong>Figure 2 — Zoom Into a Real 90&deg; Corner (Round 2).</strong>
    <em>Left:</em> A forward-only Kalman filter slightly trails behind when the car suddenly turns, because it has only seen the past. By looking a few seconds ahead, the RTS Smoother (green) hugs the 2 cm Network RTK reference track cleanly.
    <em>Right:</em> Instantaneous horizontal error over time along that same turn — spikes are noticeably trimmed during the maneuver.
  </div>
</div>

<div class="callout" style="margin-top: 12px;">
  <div class="c-title">Key Takeaway From Figures 1 &amp; 2</div>
  A forward-only Kalman filter and Stage 1 Physics produce nearly identical overall numbers (1.26 m vs. 1.265 m —
  within random noise). The real win in smoothness and corner accuracy comes from the <strong>backward RTS pass</strong>,
  which removes turning lag and cuts horizontal RMS by a verified <strong>2.7 cm</strong> overall on the audit benchmark.
</div>

<!-- ==================== PAGE 5: WHY WE TURNED OFF AI + 5-CHECK AUDIT ==================== -->
<div class="page-break"></div>
<div class="page-tight">

<div class="sec-kicker">Section 3 · Scientific Honesty &amp; Audit</div>
<h2>Why We Turned Off Machine Learning</h2>
<p class="lead">
  It is tempting to put AI inside every pipeline. Here, testing <strong>12 different ML models</strong>
  fairly — by holding out one complete drive at a time — revealed an uncomfortable truth: the AI looked
  impressive only when it accidentally <em>memorized the road</em>.
</p>

<div class="panel soft" style="padding: 11px 14px 8px 14px;">
  {chart_ml}
</div>

<div class="two-col" style="margin-top: 8px; margin-bottom: 10px;">
  <div class="mini-card accent-amber">
    <div class="mc-title">Horizontally: The Reflection Ceiling</div>
    Trees, XGBoost, LightGBM, Random Forests, Ridge/Lasso, MLPs, 1D-CNNs, and LSTMs all failed to beat
    simple Stage 1 Physics horizontally. At 1 Hz, remaining ~0.85–1.9 m errors come from radio signals
    bouncing off nearby buildings and trees — unpredictable from coordinate summaries alone.
  </div>
  <div class="mini-card accent-amber">
    <div class="mc-title">Vertically: Memorizing Local Height</div>
    Tree models got impressive-looking sub-34 cm vertical error only when given raw GPS coordinates
    that let them recognize Karachi’s local road elevation. Once we stripped out location coordinates so
    models had to generalize, <strong>Round 1 error jumped from 0.77 m to 1.79 m (+133%)</strong>.
  </div>
</div>

<h3>Five-Check Statistical &amp; Measurement Audit</h3>
<p style="font-size:8.4pt; color:#475569; margin-bottom:5px;">
  Instead of trusting headline averages, we ran five independent sanity checks to separate genuine engineering wins from noise, luck, or overfitting:
</p>
<table>
  <thead>
    <tr>
      <th style="width:20%;">Audit Check</th>
      <th style="width:26%;">What We Tested</th>
      <th style="width:29%;">Result Found</th>
      <th style="width:25%;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. Filter Gains</strong></td>
      <td>Forward KF, RTS, IMM &amp; NHC-ZUPT vs. Stage 1 (15-sec block bootstrap)</td>
      <td>Forward KF: &minus;0.2 cm (noise)<br/>RTS: <strong>&minus;2.7 cm</strong> · IMM: &minus;2.3 cm · NHC: &minus;2.5 cm</td>
      <td><span class="badge b-prod">RTS Validated</span><br/><span style="font-size:7.3pt;color:#64748B;">CI excludes zero</span></td>
    </tr>
    <tr class="zebra">
      <td><strong>2. AI Generalization</strong></td>
      <td>Route-invariant LightGBM vertical error on unseen held-out drives</td>
      <td>1.69 m &rarr; <strong>1.84 m (+15.0 cm worse)</strong><br/>Round 1 blew up +133%</td>
      <td><span class="badge b-fail">AI Demoted</span><br/><span style="font-size:7.3pt;color:#64748B;">Opt-in only + safety gate</span></td>
    </tr>
    <tr>
      <td><strong>3. Noise Floor</strong></td>
      <td>Can consumer L5 (~1.05 m jitter) verify tiny ~2–3 cm improvements?</td>
      <td>L5 1&sigma; = 1.047 m (2&sigma; = 2.094 m)<br/>&minus;31.8 dB vs. 1&sigma; (&minus;37.8 dB vs. 2&sigma;)</td>
      <td><span class="badge b-rd">NRTK Needed</span><br/><span style="font-size:7.3pt;color:#64748B;">Only 2 cm truth can verify</span></td>
    </tr>
    <tr class="hl-green">
      <td><strong>4. Self-Confidence (NIS)</strong></td>
      <td>Does the filter’s error estimate match real surprises? (Target = 3.0)</td>
      <td>Pooled: <strong>2.996</strong> (pure cancellation!)<br/>R1+R2 (n=594): <strong>1.16</strong> &middot; R3: 7.39*</td>
      <td><span class="badge b-prod">Pass (Split)</span><br/><span style="font-size:7.3pt;color:#64748B;">R1/R2 ~2.6&times; cautious; *RAIM R3=1.27</span></td>
    </tr>
    <tr class="hl-green">
      <td><strong>5. Error-Bar Honesty</strong></td>
      <td>Do “80% confidence ranges” actually contain truth 80% of the time?</td>
      <td>Raw: 28.4% inv. (33.6% full-feat.)<br/>Blind CQR: <strong>74.0%</strong> &middot; Online ACI: <strong>77.9%</strong></td>
      <td><span class="badge b-prod">Pass (ACI)</span><br/><span style="font-size:7.3pt;color:#64748B;">Adapts from past error</span></td>
    </tr>
  </tbody>
</table>

<p class="small-note" style="margin-bottom:8px;">
  <strong>Why block bootstrap &amp; NIS caveat:</strong> Consecutive 1-second readings are correlated, so significance uses <strong>15-second block-bootstrap 95% CIs</strong> (2,000 resamples); Wilcoxon p-values are secondary only. Check 4’s pooled NIS (2.996) matches the epoch-weighted average <code>(228&times;1.24 + 366&times;1.12 + 248&times;7.39)/842 &approx; 3.00</code>: R1+R2 alone (1.16) would fail (~2.6&times; too cautious), cancelling R3’s spikes. Check 5 cites both raw 80%-target baselines: full-feature (33.6%) and route-invariant (28.4%; rises to 33.1% at 90% target in Fig. 6).
</p>

<div class="fig-block" style="margin:5px 0 0 0; padding:5px 7px;">
  <img src="{fig_var}" alt="Tier 2 variance ratio diagnostic" style="max-height:43mm; width:auto; margin:0 auto;" />
  <div class="fig-cap">
    <strong>Figure 3 — Proof the ML Model Was Active (Not Flatlining).</strong>
    The predicted corrections had 44% of the real target’s variance (<em>ratio 0.44 &ge; 0.15</em>), proving the model didn’t just output zero — it actively chased session-specific noise that failed to transfer to Round 1.
  </div>
</div>
</div>

<!-- ==================== PAGE 6: AUDIT VISUALS ==================== -->
<div class="page-break"></div>
<div class="page-tight">

<div class="sec-kicker">Section 3 · Audit Diagnostics</div>
<h2>Statistical Confidence &amp; Calibration Charts</h2>
<p class="lead">
  These three diagnostic plots let you check the audit verdict visually: which algorithms genuinely
  improve accuracy, whether the filter’s uncertainty estimates are realistic, and how conformal
  calibration fixes overconfident error ranges.
</p>

<div class="fig-block" style="margin-top: 6px;">
  <img src="{fig_forest}" alt="15-epoch block-bootstrap forest plot" style="max-height:92mm; width:auto; margin:0 auto;" />
  <div class="fig-cap">
    <strong>Figure 4 — Which Algorithms Actually Help? (15-Second Block-Bootstrap Forest Plot).</strong>
    <em>How to read it:</em> Dots <strong>left of zero</strong> reduce error; dots <strong>right of zero</strong> increase error.
    If a bar crosses the dashed zero line, the change is indistinguishable from random noise.
    Notice RTS, IMM, and NHC-ZUPT sit cleanly left of zero — while route-invariant LightGBM sits clearly to the <em>right</em> (worse).
  </div>
</div>

<div class="fig-pair" style="margin-top: 12px;">
  <div class="fig-block">
    <img src="{fig_nis}" alt="Filter NIS consistency plot" />
    <div class="fig-cap">
      <strong>Figure 5 — Filter Self-Confidence (NIS Test).</strong>
      Tracks whether actual surprises match the filter’s own uncertainty. Pooled average is <strong>2.996</strong> (target 3.0), though calm clear-sky drives (R1/R2) are conservative while Round 3 carries heavy-tailed BeiDou spikes (tamed by RAIM gating).
    </div>
  </div>
  <div class="fig-block">
    <img src="{fig_uq}" alt="Uncertainty calibration reliability curve" />
    <div class="fig-cap">
      <strong>Figure 6 — Fixing Overconfident Error Bars (Route-Invariant).</strong>
      An ideal curve hugs the diagonal dashed line. Raw route-invariant quantiles miss badly: <strong>28.4%</strong> at the 80% target (33.1% at 90%; full-feature raw at 80% is 33.6%, width 0.80 m). Blind CQR hits <strong>74.0%</strong>; Online ACI hits <strong>77.9%</strong>.
    </div>
  </div>
</div>

<div class="callout" style="margin-top: 10px;">
  <div class="c-title">Plain-English Difference Between Blind CQR and Online ACI</div>
  <strong>Blind CQR</strong> calibrates its safety margin using only the other drives (zero test labels needed) — great for brand-new deployments where no ground truth arrives.
  <strong>Online ACI</strong> updates its margin one second at a time using feedback from the <em>previous</em> error — reaching nearly exact 78% coverage for an 80% target when reference feedback is available.
</div>
</div>

<!-- ==================== PAGE 7: v2.0 PURE-PHYSICS UPGRADE ==================== -->
<div class="page-break"></div>
<div class="page-tight">

<div class="sec-kicker">Section 4 · Pure-Physics Research Breakthrough</div>
<h2>v2.0 Upgrade: Beating Production With Zero AI</h2>
<p class="lead">
  After turning off overfitting ML, we asked a simpler question: <strong>can better physics alone close
  the remaining gap to AI’s best in-fold score (1.81 m 3D)</strong> — without any training data or
  map memorization? Two clean refinements got us to <strong>1.84 m 3D</strong> at 0.22 ms per snapshot.
</p>

<div class="three-col">
  <div class="mini-card accent-blue">
    <div class="mc-title">1. Gentle Outlier Gate (Huber)</div>
    Scores all three signals simultaneously against the predicted motion. Instead of harshly throwing
    away a slightly noisy stream, it smoothly dials down that stream’s trust whenever it disagrees sharply.
  </div>
  <div class="mini-card accent-green">
    <div class="mc-title">2. Calmer Vertical Model</div>
    Passenger cars move sideways fast but rarely jump vertically between seconds. Turning down expected
    vertical jitter (<code>q<sub>v</sub>=0.10</code>) cuts vertical bounce across every single drive.
  </div>
  <div class="mini-card accent-blue">
    <div class="mc-title">3. 3-Second Look-Ahead</div>
    Instead of waiting until a drive ends to run full offline smoothing, a tiny <strong>3-second buffer</strong>
    captures <strong>100%</strong> of the full offline gain — making smooth tracking nearly live.
  </div>
</div>

<h3>What Worked — Step-by-Step Ablation (n = 842 Pooled)</h3>
<p style="font-size:8.3pt; color:#475569; margin-bottom:4px;">
  Each row tests one change against the 6-State RTS baseline (<code>2.058 m</code> 3D). We also tested every variant on a synthetic <strong>+6 m / 20 s flyover ramp</strong> to make sure vertical smoothing doesn’t lag when climbing real bridges.
</p>
<table style="font-size:7.35pt;">
  <thead>
    <tr>
      <th style="width:26%;">Variant Tested</th>
      <th class="num" style="width:8.5%;">H RMS</th>
      <th class="num" style="width:8.5%;">V RMS</th>
      <th class="num" style="width:8.5%;">3D RMS</th>
      <th style="width:21.5%;">Bootstrap vs. RTS6 (1.237 m)*</th>
      <th class="num" style="width:8.5%;">Flyover V</th>
      <th class="nowrap" style="width:18.5%;">10 KM / Speed</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Baseline 6-State RTS</strong></td>
      <td class="num">1.237 m</td><td class="num">1.644 m</td><td class="num">2.058 m</td>
      <td>Reference baseline</td><td class="num">0.864 m</td><td class="nowrap">— · 0.11 ms</td>
    </tr>
    <tr class="zebra">
      <td>Calmer vertical only (<code>q<sub>v</sub>=0.10</code>)</td>
      <td class="num">1.237 m</td><td class="num">1.525 m</td><td class="num">1.964 m</td>
      <td>&minus;12.0 cm V (Helps V/3D)</td><td class="num">0.865 m</td><td class="nowrap">— · 0.10 ms</td>
    </tr>
    <tr>
      <td>Gentle Huber gate only</td>
      <td class="num">1.200 m</td><td class="num">1.511 m</td><td class="num">1.930 m</td>
      <td>&minus;3.8 / &minus;13.3 / &minus;12.8 cm</td><td class="num">—</td><td class="nowrap">5–29 mm · 0.20 ms</td>
    </tr>
    <tr class="hl-red">
      <td>Coupled gate + calmer V <em>(trap!)</em></td>
      <td class="num">1.199 m</td><td class="num">1.541 m</td><td class="num">1.952 m</td>
      <td>No clear effect (wide CI)</td><td class="num">1.268 m</td><td class="nowrap">49–93% false flags</td>
    </tr>
    <tr class="hl-green">
      <td><strong>v2.0 Decoupled (3 s lag)</strong></td>
      <td class="num">1.181 m</td><td class="num">1.413 m</td><td class="num">1.841 m</td>
      <td><strong>&minus;5.7 / &minus;23.1 / &minus;21.6 cm</strong></td><td class="num"><strong>0.859 m</strong></td><td class="nowrap"><strong>11–28 mm · 0.22 ms</strong></td>
    </tr>
    <tr class="hl-green">
      <td><strong>v2.0 Decoupled (Full offline)</strong></td>
      <td class="num">1.180 m</td><td class="num">1.413 m</td><td class="num">1.841 m</td>
      <td><strong>&minus;5.7 / &minus;23.1 / &minus;21.7 cm</strong></td><td class="num"><strong>0.865 m</strong></td><td class="nowrap"><strong>10–28 mm · 0.22 ms</strong></td>
    </tr>
    <tr class="zebra">
      <td>+ Side-slip &amp; Stop locks (NHC+ZUPT)</td>
      <td class="num">1.196 m</td><td class="num">1.402 m</td><td class="num">1.842 m</td>
      <td>Hurts H (+1.6 cm vs. above)</td><td class="num">1.313 m</td><td class="nowrap">49–59 mm · 0.27 ms</td>
    </tr>
    <tr class="hl-red">
      <td>+ Flat-road vertical lock (NHC<sub>vert</sub>)</td>
      <td class="num">1.345 m</td><td class="num">1.651 m</td><td class="num">2.130 m</td>
      <td>+10.8 cm H (<strong>Hurts!</strong>)</td><td class="num">1.827 m</td><td class="nowrap">Over-rejects · 0.26 ms</td>
    </tr>
  </tbody>
</table>

<div class="two-col" style="grid-template-columns: 1.25fr 1fr; align-items: stretch; margin-top: 8px;">
  <div class="panel soft" style="margin:0; padding:10px 12px;">
    <h3 style="margin-top:0; font-size:9.1pt;">Two Key Engineering Lessons</h3>
    <ul style="font-size:8.2pt; line-height:1.45; margin-bottom:4px;">
      <li><strong>Don’t mix the outlier test with tight smoothing.</strong> Putting <code>q<sub>v</sub>=0.10</code> inside the outlier detector shrank its tolerance <strong>400&times;</strong>, causing 49–93% false alarms on clean roads and +40 cm lag on ramps. Giving the detector its own relaxed baseline restored clean <strong>0.1–0.6%</strong> false flags on 10 KM drives.</li>
      <li><strong>Simpler beat extra car-constraint locks.</strong> Adding stop-locks (ZUPT) and lateral-slip locks (NHC) hurt horizontal error by <strong>+1.6 cm</strong> and added <strong>+45 cm climbing lag</strong> on Round 2’s flyover. Dropping them cut pooled ramp error from 3.01 m to 2.03 m.</li>
      <li><strong>Other ideas screened &amp; dropped:</strong> A 2-gear vertical IMM (1.56 m V) lost to simple fixed <code>q<sub>v</sub>=0.10</code> (1.52 m V); a 2-mode bias IMM got stuck in “drift” 91–99% of the time; sequential L5-first gating falsely rejected 73–97% of healthy BeiDou fixes.</li>
    </ul>
  </div>
  <div class="panel" style="margin:0; padding:10px 11px;">
    {chart_lag}
    <p class="small-note" style="margin:4px 0 0 0; font-size:7.3pt;">
      Plotted on the full combo curve (<code>combo_lag_curve.csv</code>). For the cleaner v2.0 winner (no NHC/ZUPT), waiting <strong>3 seconds</strong> matches full offline smoothing to <strong>0.000 m</strong> in 3D (1.841 m) on n = 842 and within &lt;1 mm H difference on both 10 KM drives.
    </p>
  </div>
</div>

<div class="callout amber" style="margin-top: 8px;">
  <div class="c-title">Honest Caveats — Where v2.0’s Gains Come From &amp; Why It Is Still R&amp;D</div>
  *<strong>All horizontal gain is Round 3:</strong> On clear-sky R1 &amp; R2, v2.0 matches RTS horizontally (0.911 vs. 0.910 m; 0.839 vs. 0.840 m) — only Round 3 improves (1.842 &rarr; 1.711 m), and against the leaderboard’s 1.218 m RTS the pooled H gain is <strong>&minus;3.8 cm</strong> (not &minus;5.7 cm vs. <code>baseline_rts6</code>). Vertical improves on all 3 drives (R1 &minus;10 cm, R2 &minus;4 cm, R3 &minus;43 cm). Expect little H gain on a clean drive. Because this combo was chosen on the same 842 epochs, it stays R&amp;D until frozen confirmation on a fresh NRTK drive.
</div>
</div>

<!-- ==================== PAGE 8: BLIND FIELD DRIVES & STRESS TESTS ==================== -->
<div class="page-break"></div>

<div class="sec-kicker">Section 5 · Robustness &amp; Field Validation</div>
<h2>Blind Field Drives &amp; Failure Stress Tests</h2>
<p class="lead">
  A good positioning engine must stay calm outside its calibration dataset and survive when satellite
  signals disappear. We ran the system blind on <strong>two unlabeled city loops (~4.7 km combined)</strong>
  and simulated both partial signal dropouts and full tunnel blackouts.
</p>

<div class="stat-row">
  <div class="stat-pill">
    <div class="sv" style="color:#0E7C66;">98.9% – 100%</div>
    <div class="sl">Out-of-domain elevation shifts caught by safety gate (only 0.24% false alarms)</div>
  </div>
  <div class="stat-pill">
    <div class="sv" style="color:#1D6FA5;">99.5%</div>
    <div class="sl">Nominal clean filter updates across 1,651 blind epochs (zero divergence)</div>
  </div>
  <div class="stat-pill">
    <div class="sv" style="color:#0F1F35;">1.1 – 2.8 cm</div>
    <div class="sl">Horizontal difference between v2.0 and production RTS on blind loops</div>
  </div>
</div>

<div class="fig-block" style="margin-top: 6px; margin-bottom: 12px;">
  <img src="{fig_20km}" alt="Two blind 10 KM loop trajectories" />
  <div class="fig-cap">
    <strong>Figure 7 — Unlabeled Blind Field Drives (10 KM Rounds 1 &amp; 2, n = 1,651 Snapshots).</strong>
    Both ~2.33 km loops (~2.8 m/s average speed) ran with zero retuning at an elevation outside the calibration rounds.
    Because there is no NRTK truth on these loops, they verify <strong>stability, not accuracy</strong>: the safety gate blocked ML (830/839 R1; 812/812 R2) and v2.0 touched only 0.1–0.6% of fixes.
  </div>
</div>

<h3>What Happens When Signals Drop Out or Black Out?</h3>
<p style="font-size:8.3pt; color:#475569; margin-bottom:4px;">
  <strong>Partial outage</strong> values show average error <em>inside the outage window</em> (full-drive RMS in parentheses).
  <strong>Blackout</strong> values test Round 2 epochs 122–181 — a <strong>stationary stop (0 m moved)</strong> — comparing live residual-velocity drift against non-causal offline RTS interpolation.
</p>
<table style="font-size:8pt;">
  <thead>
    <tr>
      <th style="width:31%;">Failure Scenario</th>
      <th style="width:23%;">What Remains Available</th>
      <th class="num" style="width:23%;">Live / Forward Error</th>
      <th class="num" style="width:23%;">Offline RTS Recovery</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Drop L5</strong> (5 – 60 sec)</td>
      <td>BeiDou B2b + Basic GPS</td>
      <td class="num">0.59 – 0.65 m window</td>
      <td class="num">0.58 – 0.63 m <span style="color:#64748B;">(0.85–0.87 full)</span></td>
    </tr>
    <tr class="zebra">
      <td><strong>Drop B2b</strong> (5 – 60 sec)</td>
      <td>Dual-Freq L5 + Basic GPS</td>
      <td class="num">0.20 – 0.47 m window</td>
      <td class="num">0.19 – 0.47 m <span style="color:#64748B;">(0.84–0.86 full)</span></td>
    </tr>
    <tr>
      <td><strong>Drop Both L5 &amp; B2b</strong> (5 – 60 sec)</td>
      <td>Basic GPS (SPP) only</td>
      <td class="num">10.38 – 10.50 m window</td>
      <td class="num">5.05 m (5 s) – 9.98 m (60 s)</td>
    </tr>
    <tr class="zebra">
      <td><strong>5 s Blackout</strong> (0 m, stopped)</td>
      <td>Coast on velocity only</td>
      <td class="num">0.10 m avg / 0.21 m exit</td>
      <td class="num">0.06 m avg (&minus;36%)</td>
    </tr>
    <tr>
      <td><strong>15 s Blackout</strong> (0 m, stopped)</td>
      <td>Coast on velocity only</td>
      <td class="num">0.42 m avg / 0.87 m exit</td>
      <td class="num">0.24 m avg (&minus;43%)</td>
    </tr>
    <tr class="zebra">
      <td><strong>30 s Blackout</strong> (0 m, stopped)</td>
      <td>Coast on velocity only</td>
      <td class="num">0.91 m avg / 1.86 m exit</td>
      <td class="num">0.27 m avg (&minus;70%)</td>
    </tr>
    <tr>
      <td><strong>60 s Blackout</strong> (0 m, stopped)</td>
      <td>Coast on velocity only</td>
      <td class="num">1.89 m avg / 3.84 m exit</td>
      <td class="num">0.31 m avg (&minus;83%)</td>
    </tr>
  </tbody>
</table>
<p class="small-note">
  <strong>Important caveat:</strong> The Round 2 blackout window sits on a parked segment (Round 2 averages 2.20 m/s at 1 Hz; blind loops ~2.8 m/s), so 0.04–0.06 m/s reflects residual-velocity drift while stopped — moving highway tunnels with turns would drift substantially faster without an IMU.
</p>

<!-- ==================== PAGE 9: STRESS-TEST DIAGNOSTIC PLOTS ==================== -->
<div class="page-break"></div>

<div class="sec-kicker">Section 5 · Failure Diagnostics</div>
<h2>Signal Outage &amp; Blackout Plots</h2>
<p class="lead" style="margin-bottom:6px;">
  Full-width diagnostic views showing how the filter shifts trust when a correction stream drops out — and how
  its 1-&sigma; uncertainty envelope behaves during a complete GPS blackout.
</p>

<div class="fig-block" style="margin-top: 4px; margin-bottom: 8px; padding: 6px 8px;">
  <img src="{fig_outage}" alt="Single-stream dropout survival analysis" style="max-height:84mm; width:auto; margin:0 auto;" />
  <div class="fig-cap" style="font-size:7.6pt; line-height:1.34; margin-top:4px; padding-top:4px;">
    <strong>Figure 8 — Single-Stream Dropout Survival (5 s to 60 s).</strong>
    <em>Top:</em> Horizontal error stays calm when only one correction stream drops out, spiking dramatically only when <em>both</em> L5 and B2b are lost simultaneously (leaving noisy L1 SPP alone).
    <em>Bottom:</em> Real-time dynamic sensor weight re-allocation automatically leans on whichever accurate signal remains healthy.
  </div>
</div>

<div class="fig-block" style="margin-top: 6px; padding: 6px 8px;">
  <img src="{fig_tunnel}" alt="100% GNSS blackout stress test on stationary stop" style="max-height:92mm; width:auto; margin:0 auto;" />
  <div class="fig-cap" style="font-size:7.6pt; line-height:1.34; margin-top:4px; padding-top:4px;">
    <strong>Figure 9 — Complete GPS Blackout on a Stationary Stop (5 s – 60 s, 0 m Moved).</strong>
    <em>Top left &amp; right:</em> Live forward coasting drifts 1.86 m over 30 s (3.84 m over 60 s) from residual velocity while parked; offline RTS bridges both ends afterward (non-causal).
    <em>Bottom left:</em> Actual 1-&sigma; position uncertainty (<code>&radic;(P<sub>EE</sub>+P<sub>NN</sub>)</code>, meters) reaches <strong>270 m</strong> at 30 s — roughly <strong>145&times; conservative</strong> vs. the 1.86 m drift because unbounded &sigma;<sub>a</sub>=2 m/s&sup2; integrates without velocity damping.
    <em>Bottom right:</em> Exit drift across all four durations with actual path traveled (0 m).
  </div>
</div>

<!-- ==================== PAGE 10: DEPLOYMENT, ROADMAP & CORE EQUATIONS ==================== -->
<div class="page-break"></div>

<div class="sec-kicker">Section 6 · Engineering &amp; Next Steps</div>
<h2>Deployment, Roadmap &amp; Promotion Checklist</h2>

<div class="two-col" style="margin-top: 8px;">
  <div class="panel soft" style="margin:0;">
    <h3 style="margin-top:0;">Edge Speed &amp; Footprint</h3>
    <table style="margin:4px 0 8px 0; font-size:8pt;">
      <thead>
        <tr><th>Pipeline Mode</th><th class="num">Time / s</th><th class="num">1 Hz CPU</th></tr>
      </thead>
      <tbody>
        <tr><td>Stage 1 + 6-State KF</td><td class="num">0.11 ms</td><td class="num">&lt;0.02%</td></tr>
        <tr class="zebra"><td>v2.0 Physics + 3 s RTS</td><td class="num">0.22 ms</td><td class="num">&lt;0.03%</td></tr>
        <tr><td>Full w/ Opt-In ML</td><td class="num">1.50 ms</td><td class="num">&lt;0.15%</td></tr>
      </tbody>
    </table>
    <p style="font-size:8pt; color:#475569; margin:0; line-height:1.42;">
      Uses <strong>&lt;42 MB RAM</strong> in single-threaded Python/NumPy — light enough for a Raspberry Pi, Jetson,
      embedded Linux box, or automotive ECU. Backed by <strong>27 automated pytest checks</strong> covering geodesy,
      filters, integrity gating, conformal ranges, and CLI smoke tests.
    </p>
  </div>

  <div class="panel soft" style="margin:0;">
    <h3 style="margin-top:0;">Next Frontier: Sub-0.50 m Horizontal</h3>
    <p style="font-size:8.1pt; line-height:1.44; margin:0 0 6px 0;">
      To break past the ~0.85–1.9 m ground-reflection ceiling, future captures need <strong>raw radio observables</strong>
      (<code>RANGECMPB</code>) instead of pre-computed coordinates (<code>BESTPOSB</code>). Two ready-made modules are built and unit-tested:
    </p>
    <ul style="font-size:8pt; line-height:1.4; margin:0;">
      <li><strong>Hatch Carrier-Phase Smoothing:</strong> Blends noisy code with smooth carrier waves (100 s window). Cut noise <strong>1.36 m &rarr; 0.15 m</strong> in <em>synthetic simulation only</em> (awaiting field radio logs).</li>
      <li><strong>Doppler Reflection Filter:</strong> Flags bounced satellites (&gt;2.5 Hz Doppler mismatch, ~0.65 m/s) before fusion.</li>
    </ul>
  </div>
</div>

<h3>Scope, Assumptions &amp; Promotion Checklist for v2.0</h3>
<div class="callout" style="margin-top: 4px; font-size:8.2pt; padding:8px 12px;">
  <strong>Honest Scope:</strong> This is a rigorous, well-validated application of textbook methods to <em>post-processed</em> NovAtel ProPak6 solutions (dual-frequency L5 + BeiDou B2b, no IMU, 842 labeled epochs / ~14 min / 1 city). Performance (~1.2 m) is comparable to good dual-frequency smartphones and well behind IMU-aided RTK/PPP-AR; stream errors are also likely correlated (shared antenna/multipath), so gains are modest over L5 alone (~10–16% H). Run this frozen checklist on a <strong>brand-new NRTK drive</strong> before promoting v2.0:
  <ol class="checklist" style="font-size:7.9pt; margin-top:4px;">
    <li><strong>Freeze knobs:</strong> Lock <em>c</em>=2.795, <code>q<sub>h</sub>=2.0</code>, <code>q<sub>v</sub>=0.10</code>, <code>q<sub>v,gate</sub>=2.0</code>, Lag=3 s (zero retuning).</li>
    <li><strong>Primary gate:</strong> 15-s block-bootstrap 95% CI upper bound &lt; 0 on 3D RMS vs. 6-State RTS, no clean-segment regression.</li>
    <li><strong>Bridge/ramp check:</strong> Confirm vertical lag across real flyovers stays below 10 cm vs. 6-State RTS.</li>
    <li><strong>Outlier sanity &amp; CI:</strong> Down-weighting stays &lt;10% on clear sky; add 3 s fixed-lag &amp; decoupled-gate unit tests.</li>
  </ol>
</div>

<div class="sec-kicker" style="margin-top: 14px;">Appendix A · Technical Reference</div>
<h2 style="font-size:13pt; margin-bottom:7px;">Core Equations (With Plain-English Meaning)</h2>

<div class="two-col" style="margin: 6px 0 8px 0;">
  <div class="eq-card">
    <div class="eq-lbl">Stage 1 · Inverse-Variance Blend</div>
    <div class="eq-math">w<sub>i</sub> = 1 / &sigma;<sub>i</sub>&sup2;, &nbsp; <b>P</b><sub>w</sub> = (&Sigma; w<sub>i</sub><b>P</b><sub>i</sub>) / (&Sigma; w<sub>i</sub>)</div>
    <div class="eq-plain">Each stream gets a vote inversely proportional to its squared uncertainty. Noisier streams automatically matter less.</div>
  </div>
  <div class="eq-card">
    <div class="eq-lbl">Local Flat-Earth Coordinates (ENU)</div>
    <div class="eq-math">N = &Delta;lat&middot;111,320 m &nbsp;|&nbsp; E = &Delta;lon&middot;111,320&middot;cos(lat<sub>0</sub>)</div>
    <div class="eq-plain">Converts latitude/longitude into simple East-North-Up meters with &lt;1 mm distortion across city-sized loops.</div>
  </div>
  <div class="eq-card">
    <div class="eq-lbl">Stage 3 · 6-State Kalman &amp; RTS Pass</div>
    <div class="eq-math"><b>x</b><sub>k</sub> = [E, N, U, v<sub>E</sub>, v<sub>N</sub>, v<sub>U</sub>]<sup>T</sup><br/><b>x</b><sub>k|N</sub> = <b>x</b><sub>k|k</sub> + <b>C</b><sub>k</sub>(<b>x</b><sub>k+1|N</sub> &minus; <b>x</b><sub>k+1|k</sub>)</div>
    <div class="eq-plain">Tracks 3D position and velocity with Joseph-form updates. Fixed-Lag RTS looks ahead at most <em>L</em> seconds (e.g., 3 s).</div>
  </div>
  <div class="eq-card">
    <div class="eq-lbl">v2.0 · Simultaneous Huber Soft Gate</div>
    <div class="eq-math"><b>R</b><sub>s,eff</sub> = <b>R</b><sub>s</sub> &middot; max(1, m<sub>s</sub> / 2.795), &nbsp; <em>s</em> &isin; {{L5, B2b, SPP}}</div>
    <div class="eq-plain">Uses relaxed <code>q<sub>v,gate</sub>=2.0</code> to compute outlier distance <em>m<sub>s</sub></em> independently of smoothing (<code>q<sub>v</sub>=0.10</code>); c = &radic;&chi;&sup2;<sub>3,0.95</sub>.</div>
  </div>
</div>

<h3>Reproducibility Commands &amp; Checksum</h3>
<pre class="cmd-box">pytest -v                                                             <span class="cmt"># 27 automated unit &amp; integration tests</span>
python verification/verify_step3_lodo_cv.py --model lightgbm          <span class="cmt"># Reproduces LODO-CV leaderboard</span>
python src/experiment_v2_five_ideas.py                                <span class="cmt"># Reproduces v2.0 five-ideas screening</span>
python src/experiment_v2_final_combo.py                               <span class="cmt"># Reproduces ablation, flyover &amp; 10KM checks</span>
python production/run_pipeline.py examples/sample_synthetic_drive.csv <span class="cmt"># Zero-setup production demo</span></pre>
<p class="small-note" style="margin-top:2px;">
  <strong>Bit-Exact Determinism Check:</strong> <code>verify_step4_determinism.py</code> produces identical <code>stage2_up.joblib</code> SHA-256 across runs:<br/>
  <code style="font-size:7pt;">317002e39ae91a37d6487b4095caf4651ab2cfc42e77892dde916d4747ecdd71</code>
</p>

<!-- ==================== PAGE 11: MODULES, RAIM & GLOSSARY ==================== -->
<div class="page-break"></div>
<div class="page-tight">

<div class="sec-kicker">Appendix B · Reference &amp; Glossary</div>
<h2>Extra Integrity Modules &amp; Plain-English Glossary</h2>

<table style="font-size:7.9pt; margin-top:4px;">
  <thead>
    <tr>
      <th style="width:24%;">Module &amp; Script</th>
      <th style="width:37%;">What It Does</th>
      <th style="width:39%;">Key Empirical Finding</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Chi&sup2; RAIM / FDE</strong><br/><code>kalman_raim_gated.py</code></td>
      <td>Tests how surprising each fix is (NIS &le; 7.815 normal, 7.8–16.3 soften, &gt;16.3 reject).</td>
      <td>Cuts Round 3 nominal Mean NIS from <strong>7.39 &rarr; 1.27</strong> (16 hard exclusions); 99.5% nominal on 10 KM drives.</td>
    </tr>
    <tr class="zebra">
      <td><strong>3-Mode IMM Filter</strong><br/><code>kalman_imm_filter.py</code></td>
      <td>Automatically shifts between Cruising, Maneuvering, and sharp Cornering motion models.</td>
      <td>Verified <strong>&minus;2.3 cm H</strong> gain vs. Stage 1 (CI [&minus;0.037, &minus;0.010] m); matches RTS smoothness.</td>
    </tr>
    <tr>
      <td><strong>NHC + ZUPT Locks</strong><br/><code>kalman_nhc_zupt_filter.py</code></td>
      <td>Assumes cars don’t slide sideways when driving and stay still when stopped (&lt;0.5 m/s).</td>
      <td>Standalone <strong>&minus;2.5 cm H</strong> gain, but adds climbing lag on flyovers when combined with v2.0.</td>
    </tr>
    <tr class="zebra">
      <td><strong>9-State Bias RTS</strong><br/><code>kalman_bias_rts_smoother.py</code></td>
      <td>Tracks slow drifting BeiDou bias (&tau; = 30 s) alongside 3D position and velocity.</td>
      <td>Helps spiky Round 3 (1.848 m 3D overall) but hurts calm R1/R2 height and misses significance.</td>
    </tr>
    <tr>
      <td><strong>Conformal UQ</strong><br/><code>conformal_uncertainty.py</code></td>
      <td>Rescales error bands using held-out residuals (Blind CQR) or past-step feedback (Online ACI).</td>
      <td>Lifts 80% error-bar coverage from <strong>28.4%</strong> (raw) to <strong>74.0%</strong> (CQR) and <strong>77.9%</strong> (ACI).</td>
    </tr>
  </tbody>
</table>

<div class="fig-block" style="margin: 6px 0 8px 0; padding: 5px 7px;">
  <img src="{fig_raim}" alt="Chi2 RAIM anomaly gating analysis" style="max-height:77mm; width:auto; margin:0 auto;" />
  <div class="fig-cap">
    <strong>Figure 10 — Chi&sup2; RAIM Anomaly Gating in Action.</strong>
    Flags and down-weights sudden multipath or BeiDou PPP convergence spikes (e.g., Round 3), keeping the nominal innovation distribution aligned with theory without destabilizing the trajectory.
  </div>
</div>

<h3>Plain-English Glossary of Terms</h3>
<div class="glossary-grid">
  <div class="gloss-item"><strong>Epoch:</strong> One 1-second timestamp snapshot containing readings from all satellite streams at the same instant.</div>
  <div class="gloss-item"><strong>RMS Error:</strong> Root Mean Square error — typical error size that penalizes large spikes more heavily than a plain average.</div>
  <div class="gloss-item"><strong>NRTK (Network RTK):</strong> Survey-grade positioning (~2 cm error) using ground reference stations; used solely as ground truth.</div>
  <div class="gloss-item"><strong>SPP / PPP-B2b / L5:</strong> Basic L1 GPS (~11 m) vs. satellite-corrected BeiDou (~2 m) vs. dual-frequency L5 (~1.4 m).</div>
  <div class="gloss-item"><strong>Multipath (NLOS):</strong> Radio signals bouncing off buildings or trees before hitting the antenna — the main remaining ~1 m error source.</div>
  <div class="gloss-item"><strong>Kalman Filter:</strong> A fast physics loop that blends each new GPS reading with where the car’s speed predicts it should be.</div>
  <div class="gloss-item"><strong>RTS Smoother:</strong> A second pass backward in time (full offline or with a 3 s lag) that removes delay on sharp corners.</div>
  <div class="gloss-item"><strong>Huber Soft Gate:</strong> Gently reduces trust in an outlier signal rather than abruptly throwing it out — order-independent across streams.</div>
  <div class="gloss-item"><strong>LODO-CV:</strong> Leave-One-Drive-Out testing — train on two drives, score strictly on the unseen third drive to prevent cheating.</div>
  <div class="gloss-item"><strong>Block Bootstrap:</strong> A fair uncertainty test that resamples 15-second chunks together so related readings don’t inflate confidence.</div>
  <div class="gloss-item"><strong>NIS (Chi&sup2; Test):</strong> Measures if the filter’s actual surprises match its predicted uncertainty (ideal mean is 3.0 in 3D).</div>
  <div class="gloss-item"><strong>CQR / ACI:</strong> Calibration wrappers that widen overconfident prediction intervals until they hit their promised coverage rate.</div>
</div>

<div class="panel soft" style="margin-top: 9px; padding: 7px 11px; font-size: 7.0pt; color: #5B6B82; display:flex; justify-content:space-between; align-items:center; gap:12px; white-space:nowrap;">
  <span><strong>Source:</strong> <code>GNSS-Accuracy-Project</code> · Regenerate with <code>python src/build_technical_report_pdf.py</code></span>
  <span><strong>License:</strong> MIT · Pure Python / NumPy</span>
</div>
</div>

</body>
</html>
"""


def main():
    browser = find_browser()
    html = build_html()

    DELIVERABLES_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        html_path = tmp_path / "report.html"
        pdf_out = tmp_path / "report.pdf"
        html_path.write_text(html, encoding="utf-8")

        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_out}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not pdf_out.exists():
            raise RuntimeError(f"Browser PDF render failed (code {res.returncode}): {res.stderr}")

        shutil.copy2(pdf_out, DELIVERABLES_PDF)
        shutil.copy2(pdf_out, ROOT_PDF)

    print(f"✓ Generated {DELIVERABLES_PDF} ({DELIVERABLES_PDF.stat().st_size:,} bytes)")
    print(f"✓ Synced    {ROOT_PDF} ({ROOT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
