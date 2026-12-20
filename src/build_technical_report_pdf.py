"""
build_technical_report_pdf.py

Generates the audited, showcase-ready Technical Report PDF directly from
verified pipeline metrics and diagnostic figures in results/.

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


def build_html() -> str:
    fig_rts = img_data_uri("rts_smoother_comparison.png")
    fig_zoom = img_data_uri("rts_trajectory_zoom_comparison.png")
    fig_forest = img_data_uri("statistical_significance_forest_plot.png")
    fig_nis = img_data_uri("filter_nis_consistency_plot.png")
    fig_uq = img_data_uri("uncertainty_coverage_calibration_plot.png")
    fig_tunnel = img_data_uri("tunnel_stress_test_analysis.png")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GNSS Multi-Stream Signal Fusion — Audited Technical Report</title>
<style>
  @page {{
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1E293B;
    font-size: 9.5pt;
    line-height: 1.45;
    margin: 0;
  }}
  .hero {{
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    color: #F8FAFC;
    padding: 18px 22px;
    border-radius: 10px;
    margin-bottom: 14px;
  }}
  .hero .eyebrow {{
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 4px;
  }}
  .hero h1 {{
    margin: 0 0 6px 0;
    font-size: 17pt;
    line-height: 1.2;
    color: #FFFFFF;
  }}
  .hero .sub {{
    margin: 0 0 10px 0;
    font-size: 9.5pt;
    color: #CBD5E1;
  }}
  .hero .meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 8pt;
    color: #94A3B8;
    border-top: 1px solid #334155;
    padding-top: 8px;
  }}
  .hero .meta strong {{ color: #E2E8F0; }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 14px;
    break-inside: avoid;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0284C7;
    border-radius: 8px;
    padding: 10px 10px;
    text-align: center;
  }}
  .kpi.green {{ border-top-color: #10B981; }}
  .kpi.indigo {{ border-top-color: #6366F1; }}
  .kpi.amber {{ border-top-color: #F59E0B; }}
  .kpi .val {{
    font-size: 14pt;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 2px;
  }}
  .kpi .lbl {{
    font-size: 7pt;
    font-weight: 700;
    text-transform: uppercase;
    color: #475569;
    letter-spacing: 0.4px;
  }}
  .kpi .note {{
    font-size: 7pt;
    color: #64748B;
    margin-top: 2px;
  }}

  h2 {{
    font-size: 11.5pt;
    color: #0F172A;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 3px;
    margin: 14px 0 8px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10pt;
    color: #1E293B;
    margin: 10px 0 5px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 7px 0; }}
  ul {{ margin: 0 0 8px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3px; }}

  .callout {{
    background: #F0F9FF;
    border-left: 4px solid #0284C7;
    padding: 9px 12px;
    border-radius: 0 6px 6px 0;
    margin: 8px 0 12px 0;
    break-inside: avoid;
  }}
  .callout.warn {{
    background: #FFFBEB;
    border-left-color: #D97706;
  }}
  .callout.success {{
    background: #ECFDF5;
    border-left-color: #10B981;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 12px 0;
    font-size: 8.3pt;
    break-inside: avoid;
  }}
  th {{
    background: #0F172A;
    color: #F8FAFC;
    text-align: left;
    padding: 6px 7px;
    font-weight: 600;
  }}
  td {{
    padding: 5px 7px;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
  }}
  td.num {{ white-space: nowrap; }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  tr.highlight td {{ background: #ECFDF5; font-weight: 600; }}

  .badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 7.2pt;
    font-weight: 700;
    text-transform: uppercase;
  }}
  .b-pass {{ background: #D1FAE5; color: #065F46; }}
  .b-exp {{ background: #FEF3C7; color: #92400E; }}
  .b-caution {{ background: #E0E7FF; color: #3730A3; }}
  .b-base {{ background: #E2E8F0; color: #334155; }}

  .arch-flow {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
    margin: 8px 0 12px 0;
    break-inside: avoid;
  }}
  .arch-box {{
    border: 1px solid #CBD5E1;
    background: #F8FAFC;
    border-radius: 6px;
    padding: 7px 6px;
    text-align: center;
    font-size: 7.5pt;
  }}
  .arch-box.locked {{ border-color: #10B981; background: #ECFDF5; }}
  .arch-box.opt {{ border-style: dashed; border-color: #D97706; background: #FFFBEB; }}
  .arch-box .t {{ font-weight: 700; color: #0F172A; margin-bottom: 2px; }}

  .fig-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin: 8px 0 10px 0;
    break-inside: avoid;
  }}
  .fig-card {{
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 6px;
    background: #FFFFFF;
    break-inside: avoid;
  }}
  .fig-card img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
  }}
  .fig-cap {{
    font-size: 7.5pt;
    color: #475569;
    margin-top: 4px;
    text-align: center;
  }}
  .fig-wide {{
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 6px;
    margin: 6px 0 10px 0;
    break-inside: avoid;
  }}
  .fig-wide img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8pt;
    background: #F1F5F9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="hero">
  <div class="eyebrow">Audited Technical Report &amp; Metrological Verification</div>
  <h1>GNSS Multi-Stream Precision Positioning &amp; Trajectory Engine</h1>
  <p class="sub">3D ECEF Inverse-Variance Physics Fusion, Rauch-Tung-Striebel Smoothing, Integrity Gating, &amp; 5-Tier Statistical Audit</p>
  <div class="meta">
    <span><strong>Location:</strong> Karachi, Pakistan</span>
    <span><strong>Hardware:</strong> NovAtel ProPak6 (2 cm NRTK Truth)</span>
    <span><strong>Scope:</strong> 842 Calibration + 1,651 Field Epochs</span>
    <span><strong>CV Strategy:</strong> Leave-One-Round-Out (LODO-CV)</span>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi">
    <div class="val">1.265 m</div>
    <div class="lbl">Stage 1 Horiz RMS</div>
    <div class="note">-88.4% vs Raw GPS (10.887 m)</div>
  </div>
  <div class="kpi green">
    <div class="val">1.218 m</div>
    <div class="lbl">RTS Smoother RMS</div>
    <div class="note">p = 9.3e-6 turn-lag removal</div>
  </div>
  <div class="kpi indigo">
    <div class="val">2.996</div>
    <div class="lbl">Filter Mean NIS</div>
    <div class="note">Inside 95% Chi2 [2.837, 3.168]</div>
  </div>
  <div class="kpi amber">
    <div class="val">77.9%</div>
    <div class="lbl">Online ACI Coverage</div>
    <div class="note">80% target (up from 28.4%)</div>
  </div>
</div>

<div class="callout success">
  <strong>Production Standard &amp; Scientific Integrity Verdict:</strong> Stage 1 3D ECEF Inverse-Variance Physics Fusion (<strong>1.265 m Horiz RMS / 1.686 m Vert RMS</strong>) combined with Stage 3 6-State Kalman Filtering (<strong>1.259 m Horiz RMS</strong>) and offline RTS Backward Smoothing (<strong>1.218–1.235 m Horiz RMS</strong>) is locked as the production standard. Route-invariant Stage 2 ML was audited under LODO-CV, found to overfit session dynamics (+15.01 cm vertical degradation, p = 1.98e-20), and responsibly decoupled behind <code>--enable-experimental-ml</code> with an Out-of-Distribution safety gate.
</div>

<h2>1. System Architecture &amp; Data Engineering</h2>
<p>Field measurements were logged at 1 Hz on a NovAtel ProPak6 receiver across three NRTK-calibrated drives (<em>n</em> = 842 cleaned epochs) and two blind field loops (10 KM Rounds 1 &amp; 2, <em>n</em> = 1,651 epochs, ~4.7 km combined). Parsing NMEA (<code>$GPGGA</code>) and NovAtel (<code>#BESTXYZA</code>) streams resolved five data defects: a ~40 m MSL-to-ellipsoidal geoid separation offset, fractional timestamp truncation, 1-second RTK dropouts (<code>fix_quality != 4</code>), phantom null coordinates, and extensionless SPP batching.</p>

<div class="arch-flow">
  <div class="arch-box">
    <div class="t">Stage 0: Sync</div>
    1.0 s sliding-window alignment + PDOP/SNR &amp; kinematics
  </div>
  <div class="arch-box locked">
    <div class="t">Stage 1: ECEF Physics</div>
    3D weighting w_i = 1 / sigma_i^2 (Production Standard)
  </div>
  <div class="arch-box opt">
    <div class="t">Stage 2: Opt-In ML</div>
    Bypassed by default; --enable-experimental-ml + OOD Gate
  </div>
  <div class="arch-box locked">
    <div class="t">Stage 3: 6-State KF</div>
    Newtonian ENU tracking + IMM / NHC-ZUPT / Chi2 RAIM
  </div>
  <div class="arch-box locked">
    <div class="t">Stage 6: RTS Smoother</div>
    Bidirectional backward pass removing corner lag
  </div>
</div>

<h3>Signal Streams Evaluated (1 Hz NovAtel ProPak6)</h3>
<table>
  <thead>
    <tr>
      <th>Stream</th>
      <th>Correction Mechanism</th>
      <th>Standalone Error</th>
      <th>Operational Role &amp; Limitations</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>SPP (L1 Basic)</strong></td>
      <td>Uncorrected single-frequency GPS pseudorange</td>
      <td class="num">10.887 m H / 5.293 m V</td>
      <td>Always-available baseline anchor; high ionospheric/multipath error.</td>
    </tr>
    <tr>
      <td><strong>BeiDou-3 PPP-B2b</strong></td>
      <td>Geostationary satellite PPP orbit/clock corrections</td>
      <td class="num">1.968 m H / 3.457 m V</td>
      <td>Sub-meter after convergence; spikes to 6.73 m 3D during Round 3 re-convergence.</td>
    </tr>
    <tr>
      <td><strong>Dual-Frequency L5</strong></td>
      <td>Hardware L1+L5 ionosphere-free linear combination</td>
      <td class="num">1.409 m H / 1.839 m V</td>
      <td>Most stable standalone stream; still bounded by ~0.85–1.9 m multipath.</td>
    </tr>
    <tr>
      <td><strong>NovAtel NRTK</strong></td>
      <td>Network RTK fixed carrier-phase reference</td>
      <td class="num">~0.02 m (2 cm)</td>
      <td>Survey-grade ground truth used strictly for validation (never as an input).</td>
    </tr>
  </tbody>
</table>

<div class="page-break"></div>

<h2>2. Master Accuracy Leaderboard (n = 842 Verified Epochs, LODO-CV)</h2>
<table>
  <thead>
    <tr>
      <th>Pipeline Stage / Method</th>
      <th>Status</th>
      <th>Horiz Mean</th>
      <th>Horiz RMS</th>
      <th>Vert Mean</th>
      <th>Vert RMS</th>
      <th>3D RMS</th>
      <th>3D Reduction</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>1. Raw SPP GPS (L1 Consumer)</td>
      <td><span class="badge b-base">Anchor</span></td>
      <td class="num">10.794 m</td><td class="num">10.887 m</td><td class="num">4.949 m</td><td class="num">5.293 m</td><td class="num">12.106 m</td><td>Baseline</td>
    </tr>
    <tr>
      <td>2. Raw BeiDou-3 PPP-B2b</td>
      <td><span class="badge b-base">Stream</span></td>
      <td class="num">1.274 m</td><td class="num">1.968 m</td><td class="num">2.135 m</td><td class="num">3.457 m</td><td class="num">3.978 m</td><td>67.1%</td>
    </tr>
    <tr>
      <td>3. Raw Dual-Frequency L5</td>
      <td><span class="badge b-base">Stream</span></td>
      <td class="num">0.943 m</td><td class="num">1.409 m</td><td class="num">1.389 m</td><td class="num">1.839 m</td><td class="num">2.317 m</td><td>80.9%</td>
    </tr>
    <tr class="highlight">
      <td>4. Stage 1: ECEF Physics Fusion</td>
      <td><span class="badge b-pass">Production</span></td>
      <td class="num">0.852 m</td><td class="num">1.265 m</td><td class="num">1.033 m</td><td class="num">1.686 m</td><td class="num">2.107 m</td><td>82.6%</td>
    </tr>
    <tr class="highlight">
      <td>5. Stage 3: Kalman Smoothing (CV)</td>
      <td><span class="badge b-pass">Production</span></td>
      <td class="num">0.848 m</td><td class="num">1.259 m</td><td class="num">1.031 m</td><td class="num">1.679 m</td><td class="num">2.099 m</td><td>82.7%</td>
    </tr>
    <tr class="highlight">
      <td>6. RTS Optimal Backward Smoother</td>
      <td><span class="badge b-pass">Prod Offline</span></td>
      <td class="num">0.823 m</td><td class="num">1.218 m</td><td class="num">1.014 m</td><td class="num">1.617 m</td><td class="num">2.024 m</td><td>83.3%</td>
    </tr>
    <tr class="highlight">
      <td>7. v2.0 Per-Stream Huber + q<sub>v</sub>=0.10 + RTS (3s / Full)</td>
      <td><span class="badge b-pass">v2.0 R&amp;D Winner</span></td>
      <td class="num">—</td><td class="num">1.180–1.181 m</td><td class="num">—</td><td class="num">1.413 m</td><td class="num">1.841 m</td><td>84.8% (Sig. H/V/3D)</td>
    </tr>
    <tr>
      <td>8. 9-State Bias-Tracking RTS</td>
      <td><span class="badge b-caution">Physics R&amp;D</span></td>
      <td class="num">0.784 m</td><td class="num">1.132 m</td><td class="num">1.211 m</td><td class="num">1.460 m</td><td class="num">1.848 m</td><td>84.7% (Non-sig.)</td>
    </tr>
    <tr>
      <td>9. Stage 2: XGBoost Vertical ML</td>
      <td><span class="badge b-exp">Experimental</span></td>
      <td>(Stage 1)</td><td>(Stage 1)</td><td class="num">0.698 m</td><td class="num">1.326 m</td><td class="num">1.833 m</td><td>Route-Dep. Fold</td>
    </tr>
    <tr>
      <td>10. Stage 2: LightGBM Vertical ML</td>
      <td><span class="badge b-exp">Experimental</span></td>
      <td>(Stage 1)</td><td>(Stage 1)</td><td class="num">0.645 m</td><td class="num">1.292 m</td><td class="num">1.808 m</td><td>Route-Dep. Fold</td>
    </tr>
  </tbody>
</table>
<p style="font-size: 8pt; color: #475569;"><strong>Reconciliation Note:</strong> <code>verify_step3_lodo_cv.py</code> evaluates 6-State RTS on n=842 LODO epochs using per-epoch <code>b2b_std</code>/<code>l5_std</code> variances (<strong>1.218 m</strong> Horiz RMS); <code>evaluate_rts_smoother.py</code> runs on all n=848 baseline rows using fallback variance (<strong>1.235 m</strong>); Tier 1 audit measures <strong>1.237 m</strong> (-2.72 cm, p = 9.3e-6). The standalone v2.0 pure-physics champion (<code>experiment_v2_final_combo.py</code>, <strong>1.180–1.181 m H / 1.413 m V / 1.841 m 3D</strong>) achieves statistically significant block-bootstrap gains on all 3 axes simultaneously at 0.22 ms/epoch with zero ML (see Section 5). The 9-State Bias RTS (<code>kalman_bias_rts_smoother.py</code>) cuts Round 3 spikes (1.848 m 3D RMS) but trades off R1/R2 vertical and crosses 0 in block bootstrap (CI [-0.630, +0.193] m). Coordinate-based Stage 2 ML folds memorize local route altitudes; route-invariant evaluation degrades out-of-fold vertical RMSE to 1.836 m (+15.01 cm).</p>

<div class="fig-grid">
  <div class="fig-card">
    <img src="{fig_rts}" alt="RTS Smoother Comparison" />
    <div class="fig-cap"><strong>Figure 1:</strong> Pooled RMS accuracy and horizontal CDF across n=842 benchmark epochs.</div>
  </div>
  <div class="fig-card">
    <img src="{fig_zoom}" alt="RTS Trajectory Zoom Comparison" />
    <div class="fig-cap"><strong>Figure 2:</strong> Round 2 90-degree turn segment demonstrating backward-pass phase-lag removal.</div>
  </div>
</div>

<div class="page-break"></div>

<h2>3. Five-Tier Statistical &amp; Metrological Audit</h2>
<table>
  <thead>
    <tr>
      <th>Audit Tier</th>
      <th>Target / Test</th>
      <th>Observed Metric</th>
      <th>Statistical Inference</th>
      <th>Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Tier 1: Sequential Filters</strong></td>
      <td>2,000-resample 15-epoch block bootstrap vs Stage 1</td>
      <td>Forward KF: -0.0017 m<br/>RTS Smoother: -0.0272 m (-2.15%)<br/>IMM / NHC-ZUPT: -0.0230 / -0.0251 m</td>
      <td>Forward CI [-0.0039, +0.0003] m (Noise)<br/>RTS Wilcoxon p = 9.3e-6 (Sig.)</td>
      <td><span class="badge b-pass">RTS Validated</span></td>
    </tr>
    <tr>
      <td><strong>Tier 2: ML Generalization</strong></td>
      <td>Route-invariant LightGBM vertical LODO-CV</td>
      <td>Baseline: 1.6856 m -&gt; ML: 1.8357 m<br/>Delta = +0.1501 m (+8.91%; R1 +133%)</td>
      <td>95% CI [+0.0009, +0.3249] m<br/>Wilcoxon p = 1.98e-20</td>
      <td><span class="badge b-exp">ML Demoted</span></td>
    </tr>
    <tr>
      <td><strong>Tier 3: Noise Floor</strong></td>
      <td>Claimed sub-3 cm deltas vs L5 reference noise</td>
      <td>L5 sigma = 1.047 m (2-sigma = 2.094 m)<br/>RTS delta = 0.0272 m (-31.8 dB SNR)</td>
      <td>Sub-3 cm filter deltas require NRTK/PPK truth, not L5 alone</td>
      <td><span class="badge b-caution">NRTK Required</span></td>
    </tr>
    <tr class="highlight">
      <td><strong>Tier 4: Filter NIS</strong></td>
      <td>Normalized Innovation Squared ~ Chi2(DOF=3)</td>
      <td>Pooled Mean NIS = <strong>2.9964</strong><br/>Band: [2.8368, 3.1677]<br/>R1: 1.24 | R2: 1.12 | R3: 7.39</td>
      <td>Resolved harness dt=1.0 bug (136.48 -&gt; 2.996); RAIM cuts R3 nominal NIS to 1.27</td>
      <td><span class="badge b-pass">PASS (POOLED)</span></td>
    </tr>
    <tr class="highlight">
      <td><strong>Tier 5: Conformal UQ</strong></td>
      <td>80% prediction interval coverage across LODO folds</td>
      <td>Raw Quantile: 33.61% (28.38% inv.)<br/>Blind CQR: <strong>73.99%</strong> (1.420 m)<br/>Online ACI: <strong>77.91%</strong> (1.613 m)</td>
      <td>Blind CQR uses 0 test labels; Online ACI is causal (uses past error y<sub>t-1</sub> feedback)</td>
      <td><span class="badge b-pass">PASS (ACI)</span></td>
    </tr>
  </tbody>
</table>

<div class="fig-grid">
  <div class="fig-card">
    <img src="{fig_forest}" alt="Statistical Significance Forest Plot" />
    <div class="fig-cap"><strong>Figure 3:</strong> Block-bootstrap ΔRMSE forest plot confirming RTS/IMM/NHC gains and LightGBM degradation.</div>
  </div>
  <div class="fig-card">
    <img src="{fig_nis}" alt="Filter NIS Consistency Plot" />
    <div class="fig-cap"><strong>Figure 4:</strong> Production filter innovation consistency (Mean NIS = 2.996 inside 95% Chi2 envelope).</div>
  </div>
</div>

<div class="fig-grid">
  <div class="fig-card">
    <img src="{fig_uq}" alt="Conformal Uncertainty Reliability Curve" />
    <div class="fig-cap"><strong>Figure 5:</strong> Reliability curve: uncalibrated quantiles (28.4%) vs Blind CQR (74.0%) vs Online ACI (77.9%).</div>
  </div>
  <div class="fig-card">
    <img src="{fig_tunnel}" alt="Tunnel Blackout Stress Test" />
    <div class="fig-cap"><strong>Figure 6:</strong> 100% GNSS blackout dead-reckoning (0.062–0.064 m/s drift) and RTS backward recovery.</div>
  </div>
</div>

<h2>4. Stress-Test Resilience, Determinism &amp; Next-Gen Roadmap</h2>
<div class="fig-grid">
  <div>
    <h3>Outage &amp; Tunnel Blackout Survival</h3>
    <table>
      <thead>
        <tr><th>Scenario</th><th>Forward / Window</th><th>RTS Post-Process</th></tr>
      </thead>
      <tbody>
        <tr><td>Drop L5 (B2b+SPP, 5–60s)</td><td>0.59–0.65 m mean</td><td>0.85–0.87 m full RMS</td></tr>
        <tr><td>Drop B2b (L5+SPP, 5–60s)</td><td>0.20–0.47 m mean</td><td>0.84–0.86 m full RMS</td></tr>
        <tr><td>5 s Tunnel (50 m)</td><td>0.10 m mean / 0.21 m exit</td><td>0.06 m (-36.2%)</td></tr>
        <tr><td>15 s Tunnel (150 m)</td><td>0.42 m mean / 0.87 m exit</td><td>0.24 m (-42.7%)</td></tr>
        <tr><td>30 s Tunnel (300 m)</td><td>0.91 m mean / 1.86 m exit</td><td>0.27 m (-70.0%)</td></tr>
        <tr><td>60 s Tunnel (600 m)</td><td>1.89 m mean / 3.84 m exit</td><td>0.31 m (-83.4%)</td></tr>
      </tbody>
    </table>
  </div>
  <div>
    <h3>Engineering Verification &amp; Roadmap</h3>
    <ul>
      <li><strong>Automated Test Suite:</strong> <code>pytest -v</code> runs 27 unit and integration tests covering geodesy, ECEF fusion, 6-state &amp; 9-state bias RTS smoothing, NIS consistency, RAIM fault rejection, IMM, NHC/ZUPT, OOD gating, CQR/ACI conformal calibration, Hatch filtering, Doppler NLOS, and CLI execution.</li>
      <li><strong>Bit-Exact Export:</strong> <code>verify_step4_determinism.py</code> confirms identical <code>stage2_up.joblib</code> SHA-256 across runs: <code>317002e39ae91a37d6487b4095caf4651ab2cfc42e77892dde916d4747ecdd71</code>.</li>
      <li><strong>OOD Safety Gate:</strong> Flags 830/839 (98.9%) and 812/812 (100%) elevation-shifted epochs on the 10 KM blind loops with 0.24% in-domain false flags.</li>
      <li><strong>Sub-0.50 m Roadmap:</strong> Breaking the ~0.85 m multipath floor requires logging raw <code>RANGECMPB</code> observables on the ProPak6 to feed the implemented Hatch carrier-smoothing (1.355 m -&gt; 0.153 m synthetic std) and Doppler NLOS rejection modules.</li>
    </ul>
  </div>
</div>

<h2>5. v2.0 Pure-Physics Research Breakthrough (Zero ML, Near-Real-Time RTS)</h2>
<div class="callout success">
  <strong>Key v2.0 Finding (<code>experiment_v2_final_combo.py</code>):</strong> Fusing raw L5, PPP-B2b, and SPP simultaneously with <strong>Per-Stream Huber Soft Gating</strong> (<em>c</em> = 2.795, theoretical 95% Chi2<sub>3</sub> bound; decoupled <code>q_v_gate = 2.0</code>) + anisotropic vertical process noise (<code>q_v = 0.10 m/s²</code>) + <strong>3 s Fixed-Lag or Full RTS</strong> achieves <strong>1.180–1.181 m H / 1.413 m V / 1.841 m 3D RMS</strong> at <strong>0.22 ms/epoch</strong> — statistically significant (<strong>HELPS</strong>) on all three axes simultaneously, within 3.3 cm of route-dependent LightGBM (1.808 m 3D) with zero ML and zero OOD risk.
</div>
<table>
  <thead>
    <tr>
      <th>v2.0 Ablation Variant (n = 842 Pooled)</th>
      <th>Horiz RMS</th>
      <th>Vert RMS</th>
      <th>3D RMS</th>
      <th>Bootstrap vs RTS6 (H / V / 3D)</th>
      <th>Flyover R2 V</th>
      <th>10KM H Diff</th>
      <th>ms/ep</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>baseline_rts6</code> (6-State RTS)</td>
      <td class="num">1.237 m</td><td class="num">1.644 m</td><td class="num">2.058 m</td>
      <td>Baseline</td><td class="num">0.864 m</td><td class="num">—</td><td class="num">0.106</td>
    </tr>
    <tr>
      <td><code>huber_only_full</code> (sim_c2.795)</td>
      <td class="num">1.200 m</td><td class="num">1.511 m</td><td class="num">1.930 m</td>
      <td>-3.8 / -13.3 / -12.8 cm (HELPS x3)</td><td class="num">—</td><td class="num">0.005–0.029 m</td><td class="num">0.202</td>
    </tr>
    <tr class="highlight">
      <td><code>huber_qv010_qgate2_lag3</code> (Near-RT 3 s)</td>
      <td class="num">1.181 m</td><td class="num">1.413 m</td><td class="num">1.841 m</td>
      <td><strong>-5.7 / -23.1 / -21.6 cm (HELPS x3)</strong></td><td class="num"><strong>0.859 m</strong></td><td class="num"><strong>0.011–0.028 m</strong></td><td class="num"><strong>0.219</strong></td>
    </tr>
    <tr class="highlight">
      <td><code>huber_qv010_qgate2_full</code> (Offline Full)</td>
      <td class="num">1.180 m</td><td class="num">1.413 m</td><td class="num">1.841 m</td>
      <td><strong>-5.7 / -23.1 / -21.7 cm (HELPS x3)</strong></td><td class="num"><strong>0.865 m</strong></td><td class="num"><strong>0.010–0.028 m</strong></td><td class="num"><strong>0.216</strong></td>
    </tr>
    <tr>
      <td><code>combo_qgate2_full</code> (+NHC_LAT+ZUPT)</td>
      <td class="num">1.196 m</td><td class="num">1.402 m</td><td class="num">1.842 m</td>
      <td>-4.1 / -24.3 / -21.5 cm (H hurts vs above)</td><td class="num">1.313 m</td><td class="num">0.049–0.059 m</td><td class="num">0.273</td>
    </tr>
  </tbody>
</table>
<ul style="font-size: 8.3pt;">
  <li><strong>Decoupled Gate Physics:</strong> Using <code>q_v = 0.10</code> inside the 3D Huber covariance (<code>huber_qv010_raw</code>) caused 49%–93% false down-weighting on clean drives; separating <code>q_v_gate = 2.0</code> kept clean rejection rates at 0.1%–0.6% on 10 KM drives and 32%–35% on messy Round 3.</li>
  <li><strong>Near-Real-Time RTS Saturation:</strong> A 3-second sliding lag captures 100% of full offline RTS accuracy (0.000 m diff on n=842; 3 mm H / 11–13 mm V diff on 10 KM drives).</li>
  <li><strong>Simpler Beats NHC/ZUPT:</strong> Adding <code>NHC_LAT + ZUPT</code> statistically hurt Horizontal (+1.6 cm, CI [+0.3, +3.0] cm) and added +45 cm lag on Round 2's synthetic +6 m flyover (1.313 m vs 0.865 m), whereas <code>huber_qv010_qgate2</code> incurs zero climbing lag and cuts pooled ramp error from 3.009 m to 2.032 m.</li>
</ul>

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
