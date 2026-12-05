#!/usr/bin/env python3
"""Build self-contained 16:9 HTML + PDF presentation: SATI ver.4 vs ver.3 (Balanced 50/50, Combined).

Outputs to `presentations/05_ver4_vs_ver3/`:
  - SATI_v4_vs_v3_combined.html  (interactive 8-slide deck, base64-embedded 200-DPI PNG charts)
  - SATI_v4_vs_v3_combined.pdf   (exact 16:9 8-page PDF rendered via Chrome/Edge headless)
  - charts/*.png                 (copied 200-DPI Combined comparison charts)
"""

import base64
import shutil
import subprocess
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC_CHARTS = ROOT / "results" / "ver4" / "charts"
DST_CHARTS = HERE / "charts"
DST_CHARTS.mkdir(exist_ok=True, parents=True)

HTML_OUT = HERE / "SATI_v4_vs_v3_combined.html"
PDF_OUT = HERE / "SATI_v4_vs_v3_combined.pdf"

# Copy charts into presentation folder
CHART_FILES = [
    "01_dataset_size_v3_vs_v4.png",
    "02_cv5fold_f1_v3_vs_v4.png",
    "03_3seeds_f1_auc_brier_v3_vs_v4.png",
    "04_holdout_and_delta_v3_vs_v4.png",
    "05_source_calibration_risk_v3_vs_v4.png",
]
chart_b64 = {}
for fn in CHART_FILES:
    src = SRC_CHARTS / fn
    dst = DST_CHARTS / fn
    shutil.copy2(src, dst)
    chart_b64[fn] = "data:image/png;base64," + base64.b64encode(src.read_bytes()).decode("ascii")

# Load exact CSV results
cv3 = pd.read_csv(ROOT / "results/ver3/cv_5fold/cv_summary.csv")
cv4 = pd.read_csv(ROOT / "results/ver4/cv_5fold/cv_summary.csv")
ex3 = pd.read_csv(ROOT / "results/ver3/cv_3seeds_extra/summary_real_only.csv")
ex4 = pd.read_csv(ROOT / "results/ver4/cv_3seeds_extra/summary_real_only.csv")
ho3 = pd.read_csv(ROOT / "results/ver3/cv_5fold/holdout_test_results.csv")
ho4 = pd.read_csv(ROOT / "results/ver4/cv_5fold/holdout_test_results.csv")
cm3 = pd.read_csv(ROOT / "results/ver3/cv_5fold/confusion_matrix_best_real_only.csv", index_col=0)
cm4 = pd.read_csv(ROOT / "results/ver4/cv_5fold/confusion_matrix_best_real_only.csv", index_col=0)

# Build dynamic HTML table rows for Slide 4 (5-Fold Combined)
s3_cv = cv3[(cv3.scope == "real_only") & (cv3.feat_set == "combined")].set_index("model")
s4_cv = cv4[(cv4.scope == "real_only") & (cv4.feat_set == "combined")].set_index("model")
cv_order = ["XGBoost", "Linear SVM", "Multinomial NB", "Random Forest", "Logistic Regression"]
rows_cv5 = []
for idx, m in enumerate(cv_order):
    r3, r4 = s3_cv.loc[m], s4_cv.loc[m]
    df1 = (r4.f1_mean - r3.f1_mean) * 100
    dacc = (r4.accuracy_mean - r3.accuracy_mean) * 100
    hl = ' class="row-top"' if idx == 0 else ""
    badge_cls = "badge-up" if df1 >= 0 else "badge-dn"
    rows_cv5.append(
        f"<tr{hl}>"
        f"<td class='col-m'>{m}</td>"
        f"<td class='num muted'>{r3.accuracy_mean*100:.2f}%</td>"
        f"<td class='num strong'>{r4.accuracy_mean*100:.2f}%</td>"
        f"<td class='num muted'>{r3.f1_mean*100:.2f}% ± {r3.f1_std*100:.2f}%</td>"
        f"<td class='num strong teal'>{r4.f1_mean*100:.2f}% ± {r4.f1_std*100:.2f}%</td>"
        f"<td class='num'><span class='{badge_cls}'>{df1:+.2f}%</span></td>"
        f"<td class='num muted'>{r4.precision_mean*100:.2f}% / {r4.recall_mean*100:.2f}%</td>"
        f"</tr>"
    )
TABLE_CV5 = "\n".join(rows_cv5)

# Build dynamic HTML table rows for Slide 5 (3-Seed x 5-Fold Combined)
s3_ex = ex3[ex3.feat == "both"].set_index("model")
s4_ex = ex4[ex4.feat == "both"].set_index("model")
ex_order = ["XGBoost", "Random Forest", "Multinomial NB", "Linear SVM", "Logistic Regression"]
rows_ex3 = []
for idx, m in enumerate(ex_order):
    r3, r4 = s3_ex.loc[m], s4_ex.loc[m]
    df1 = (r4.f1_mean - r3.f1_mean) * 100
    dauc = r4.auc_mean - r3.auc_mean
    dbr = r4.brier_mean - r3.brier_mean
    hl = ' class="row-top"' if idx == 0 else ""
    rows_ex3.append(
        f"<tr{hl}>"
        f"<td class='col-m'>{m}</td>"
        f"<td class='num muted'>{r3.f1_mean*100:.2f}%</td>"
        f"<td class='num strong teal'>{r4.f1_mean*100:.2f}% <span class='badge-up'>{df1:+.2f}%</span></td>"
        f"<td class='num muted'>{r3.auc_mean:.4f}</td>"
        f"<td class='num strong'>{r4.auc_mean:.4f} <span class='badge-up'>{dauc:+.4f}</span></td>"
        f"<td class='num muted'>{r3.brier_mean:.4f}</td>"
        f"<td class='num strong'>{r4.brier_mean:.4f} <span class='badge-up'>{dbr:+.4f}</span></td>"
        f"</tr>"
    )
TABLE_EX3 = "\n".join(rows_ex3)

# Confusion matrix values (best combined = XGBoost, OOF real_only)
tn3, fp3 = int(cm3.iloc[0, 0]), int(cm3.iloc[0, 1])
fn3, tp3 = int(cm3.iloc[1, 0]), int(cm3.iloc[1, 1])
tn4, fp4 = int(cm4.iloc[0, 0]), int(cm4.iloc[0, 1])
fn4, tp4 = int(cm4.iloc[1, 0]), int(cm4.iloc[1, 1])

# Hold-out stats
s3_ho = ho3[ho3.feat_set == "combined"].set_index("model")
s4_ho = ho4[ho4.feat_set == "combined"].set_index("model")
svm_ho_v3, svm_ho_v4 = s3_ho.loc["Linear SVM", "f1"] * 100, s4_ho.loc["Linear SVM", "f1"] * 100
rf_ho_v3, rf_ho_v4 = s3_ho.loc["Random Forest", "f1"] * 100, s4_ho.loc["Random Forest", "f1"] * 100
xgb_ho_v3, xgb_ho_v4 = s3_ho.loc["XGBoost", "f1"] * 100, s4_ho.loc["XGBoost", "f1"] * 100

HTML = f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SATI (สติ) — เปรียบเทียบ Balanced 50/50: ver.4 vs ver.3 (Combined)</title>
<style>
  :root {{
    --navy: #0F172A;
    --navy-2: #1E293B;
    --teal: #0D9488;
    --teal-dark: #0F766E;
    --teal-soft: #F0FDFA;
    --teal-border: #99F6E4;
    --slate: #475569;
    --muted: #64748B;
    --border: #CBD5E1;
    --line: #E2E8F0;
    --bg: #F8FAFC;
    --white: #FFFFFF;
    --green: #15803D;
    --green-soft: #DCFCE7;
    --red: #B91C1C;
    --red-soft: #FEE2E2;
    --amber: #B45309;
    --amber-soft: #FEF3C7;
    --blue: #1D4ED8;
    --blue-soft: #DBEAFE;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    font-family: "Leelawadee UI", "Tahoma", "Segoe UI", sans-serif;
    background: #0B1120;
    color: var(--navy);
    height: 100%;
    overflow: hidden;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  /* Viewport stage for interactive presentation */
  #stage {{
    position: fixed;
    inset: 0 0 50px 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    padding: 12px;
  }}

  .slide {{
    width: 1280px;
    height: 720px;
    background: var(--white);
    position: relative;
    overflow: hidden;
    display: none;
    flex-direction: column;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.48);
    border-radius: 6px;
    transform-origin: center center;
  }}

  .slide.active {{
    display: flex;
  }}

  /* Top accent strip */
  .top-bar {{
    height: 7px;
    background: linear-gradient(90deg, #0F172A 0%, #0D9488 65%, #14B8A6 100%);
    flex-shrink: 0;
  }}

  /* Header */
  .hdr {{
    padding: 18px 40px 12px 40px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    border-bottom: 1.5px solid var(--line);
    flex-shrink: 0;
  }}

  .hdr-tag {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--teal);
    margin-bottom: 3px;
  }}

  .hdr h1 {{
    font-size: 24px;
    font-weight: 700;
    color: var(--navy);
    line-height: 1.22;
  }}

  .hdr-sub {{
    font-size: 12.5px;
    color: var(--muted);
    margin-top: 2px;
  }}

  .hdr-pill {{
    background: var(--teal-soft);
    border: 1px solid var(--teal-border);
    color: var(--teal-dark);
    font-size: 12px;
    font-weight: 700;
    padding: 6px 14px;
    border-radius: 999px;
    white-space: nowrap;
  }}

  /* Body */
  .body {{
    flex: 1;
    padding: 18px 40px 14px 40px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 0;
  }}

  /* Footer */
  .ftr {{
    height: 32px;
    padding: 0 40px;
    border-top: 1px solid var(--line);
    background: var(--bg);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
    flex-shrink: 0;
  }}

  /* Cover slide */
  .slide-cover {{
    background: radial-gradient(circle at 82% 20%, #134E4A 0%, #0F172A 55%, #090E1A 100%);
    color: var(--white);
  }}
  .cover-wrap {{
    flex: 1;
    padding: 58px 68px 44px 68px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
  }}
  .cover-eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: rgba(20, 184, 166, 0.16);
    border: 1px solid rgba(45, 212, 191, 0.45);
    color: #5EEAD4;
    padding: 7px 16px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    width: fit-content;
  }}
  .cover-title {{
    font-size: 46px;
    font-weight: 700;
    line-height: 1.18;
    margin-top: 22px;
    letter-spacing: -0.01em;
  }}
  .cover-title span {{
    color: #2DD4BF;
  }}
  .cover-desc {{
    font-size: 18px;
    color: #CBD5E1;
    margin-top: 16px;
    line-height: 1.55;
    max-width: 820px;
  }}
  .cover-kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 18px;
    margin-top: 28px;
  }}
  .kpi-dark {{
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-top: 3px solid #2DD4BF;
    border-radius: 10px;
    padding: 18px 20px;
  }}
  .kpi-dark .val {{
    font-size: 31px;
    font-weight: 700;
    color: #FFFFFF;
  }}
  .kpi-dark .val small {{
    font-size: 15px;
    color: #5EEAD4;
    font-weight: 700;
  }}
  .kpi-dark .lbl {{
    font-size: 12.5px;
    color: #CBD5E1;
    margin-top: 5px;
    line-height: 1.35;
  }}
  .cover-meta {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 18px;
    border-top: 1px solid rgba(255, 255, 255, 0.14);
    font-size: 13px;
    color: #94A3B8;
  }}

  /* Cards & Grids */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}

  .card {{
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 12px 15px;
  }}
  .card-teal {{
    background: var(--teal-soft);
    border: 1px solid var(--teal-border);
    border-left: 4px solid var(--teal);
  }}
  .card-navy {{
    background: #F1F5F9;
    border: 1px solid var(--border);
    border-left: 4px solid var(--navy);
  }}
  .card-amber {{
    background: var(--amber-soft);
    border: 1px solid #FDE68A;
    border-left: 4px solid var(--amber);
  }}
  .card h3 {{
    font-size: 13.5px;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 5px;
  }}
  .card p, .card li {{
    font-size: 12.2px;
    color: var(--slate);
    line-height: 1.48;
  }}
  .card ul {{
    padding-left: 18px;
  }}
  .card li {{ margin-bottom: 3px; }}

  /* Chart frames */
  .chart-box {{
    background: var(--white);
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 0;
  }}
  .chart-box img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
  }}

  /* Tables */
  table.data {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    background: var(--white);
    border: 1px solid var(--line);
    border-radius: 8px;
    overflow: hidden;
  }}
  table.data th {{
    background: var(--navy-2);
    color: var(--white);
    font-weight: 700;
    padding: 7px 10px;
    text-align: left;
    font-size: 11.4px;
  }}
  table.data th.num, table.data td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.data td {{
    padding: 6.5px 10px;
    border-bottom: 1px solid var(--line);
    color: var(--navy);
  }}
  table.data tr:last-child td {{ border-bottom: none; }}
  table.data tr.row-top td {{ background: #F0FDFA; }}
  td.col-m {{ font-weight: 700; }}
  td.muted {{ color: var(--muted); }}
  td.strong {{ font-weight: 700; }}
  td.teal {{ color: var(--teal-dark); }}

  .badge-up {{
    display: inline-block;
    background: var(--green-soft);
    color: var(--green);
    font-weight: 700;
    font-size: 10.8px;
    padding: 1.5px 6px;
    border-radius: 999px;
  }}
  .badge-dn {{
    display: inline-block;
    background: var(--red-soft);
    color: var(--red);
    font-weight: 700;
    font-size: 10.8px;
    padding: 1.5px 6px;
    border-radius: 999px;
  }}

  /* Pipeline flow (Slide 2) */
  .flow {{
    display: grid;
    grid-template-columns: 1.2fr 28px 1.2fr 28px 1.1fr 28px 1.2fr;
    align-items: center;
    gap: 6px;
  }}
  .flow-arrow {{
    text-align: center;
    font-size: 22px;
    font-weight: 700;
    color: var(--teal);
  }}
  .flow-step {{
    border: 1.5px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    background: var(--white);
    height: 215px;
    display: flex;
    flex-direction: column;
  }}
  .flow-step .fs-hdr {{
    background: var(--navy-2);
    color: var(--white);
    padding: 8px 12px;
    font-size: 12.5px;
    font-weight: 700;
  }}
  .flow-step.teal-step {{ border-color: var(--teal); }}
  .flow-step.teal-step .fs-hdr {{ background: var(--teal); }}
  .flow-step .fs-body {{
    padding: 10px 12px;
    font-size: 11.8px;
    color: var(--slate);
    line-height: 1.5;
    flex: 1;
  }}
  .flow-step .big {{
    font-size: 24px;
    font-weight: 700;
    color: var(--navy);
    margin: 2px 0 4px 0;
  }}
  .flow-step.teal-step .big {{ color: var(--teal-dark); }}

  /* Mini Confusion Matrices (Slide 6) */
  table.cm {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.8px;
    text-align: center;
  }}
  table.cm th {{
    background: #E2E8F0;
    color: var(--navy);
    padding: 5px 6px;
    font-size: 11px;
    border: 1px solid #CBD5E1;
  }}
  table.cm td {{
    padding: 7px 6px;
    border: 1px solid #CBD5E1;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .cm-ok {{ background: #DCFCE7; color: #166534; }}
  .cm-err {{ background: #FEE2E2; color: #991B1B; }}

  /* Bottom interactive toolbar */
  #toolbar {{
    position: fixed;
    left: 0; right: 0; bottom: 0;
    height: 50px;
    background: #0F172A;
    border-top: 1px solid #1E293B;
    color: #E2E8F0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
    font-size: 13px;
    z-index: 50;
  }}
  .tb-group {{ display: flex; align-items: center; gap: 8px; }}
  .tb-btn {{
    background: #1E293B;
    color: #F8FAFC;
    border: 1px solid #334155;
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12.5px;
    cursor: pointer;
    font-family: inherit;
    font-weight: 600;
  }}
  .tb-btn:hover {{ background: #334155; }}
  .tb-btn.primary {{ background: #0D9488; border-color: #0D9488; }}
  .tb-btn.primary:hover {{ background: #0F766E; }}
  #progress-wrap {{
    width: 190px;
    height: 6px;
    background: #1E293B;
    border-radius: 999px;
    overflow: hidden;
  }}
  #progress-bar {{
    height: 100%;
    background: #14B8A6;
    transition: width 0.2s ease;
  }}

  /* Overview grid modal */
  #overview {{
    position: fixed;
    inset: 0 0 50px 0;
    background: rgba(9, 14, 26, 0.94);
    z-index: 40;
    display: none;
    padding: 28px;
    overflow-y: auto;
  }}
  #overview.open {{ display: block; }}
  .ov-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 16px;
    max-width: 1180px;
    margin: 0 auto;
  }}
  .ov-item {{
    background: #1E293B;
    border: 2px solid #334155;
    border-radius: 8px;
    padding: 14px 16px;
    color: #F8FAFC;
    cursor: pointer;
    transition: border-color 0.15s, transform 0.15s;
  }}
  .ov-item:hover, .ov-item.current {{ border-color: #2DD4BF; transform: translateY(-2px); }}
  .ov-num {{ color: #5EEAD4; font-size: 12px; font-weight: 700; margin-bottom: 4px; }}
  .ov-title {{ font-size: 14px; font-weight: 700; line-height: 1.35; }}

  /* Exact 16:9 PDF Print layout */
  @page {{
    size: 1280px 720px;
    margin: 0;
  }}
  @media print {{
    html, body {{
      background: white !important;
      height: auto !important;
      overflow: visible !important;
    }}
    #toolbar, #overview {{ display: none !important; }}
    #stage {{
      position: static !important;
      display: block !important;
      padding: 0 !important;
      inset: auto !important;
      overflow: visible !important;
    }}
    .slide {{
      display: flex !important;
      transform: none !important;
      box-shadow: none !important;
      border-radius: 0 !important;
      width: 1280px !important;
      height: 720px !important;
      page-break-after: always;
      break-after: page;
    }}
    .slide:last-child {{
      page-break-after: auto;
      break-after: auto;
    }}
  }}
</style>
</head>
<body>

<div id="stage">

  <!-- SLIDE 1: COVER -->
  <section class="slide slide-cover active" data-title="หน้าปก: SATI ver.4 vs ver.3 (Combined)">
    <div class="cover-wrap">
      <div>
        <div class="cover-eyebrow">SATI (สติ) · Thai SMS Scam Detection · Dataset &amp; CV Update</div>
        <div class="cover-title">เปรียบเทียบชุดข้อมูล Balanced 50/50<br><span>ver.4 vs ver.3 (Combined)</span></div>
        <div class="cover-desc">
          ผลการผสานชุดข้อมูล SMS จริงชุดใหม่ 2 ไฟล์ (<code>data_5_12_2026.csv</code> และ <code>smsByNice.csv</code>)
          เข้าสู่ Pipeline มาตรฐาน Zero Data Leakage และประเมินประสิทธิภาพเฉพาะชุดฟีเจอร์
          <strong style="color:#fff;">Combined (TF-IDF + 25 Handcrafted Features)</strong> ด้วย PyThaiNLP <code>newmm</code> + 5 โมเดล ML
        </div>
      </div>

      <div class="cover-kpis">
        <div class="kpi-dark">
          <div class="val">+244 <small>แถว</small></div>
          <div class="lbl">ข้อมูลจริง (Real SMS) เพิ่มขึ้น<br>1,340 → <strong>1,584 แถว</strong> (+18.2%)</div>
        </div>
        <div class="kpi-dark">
          <div class="val">5 / 5 <small>โมเดล</small></div>
          <div class="lbl">ver.4 ชนะ ver.3 ครบทุกโมเดล<br>ทั้ง 5-Fold F1 และ 3-Seed F1</div>
        </div>
        <div class="kpi-dark">
          <div class="val">5 / 5 <small>100%</small></div>
          <div class="lbl">ROC-AUC &amp; Brier Score ดีขึ้นทุกตัว<br>Brier ต่ำสุด <strong>0.0480</strong> (XGBoost)</div>
        </div>
        <div class="kpi-dark">
          <div class="val">94.38% <small>F1</small></div>
          <div class="lbl">5-Fold CV สูงสุด (XGBoost)<br>และ Hold-out Test (Linear SVM)</div>
        </div>
      </div>

      <div class="cover-meta">
        <span>โครงงาน สติ (SATI): ระบบประเมินความเสี่ยงข้อความ SMS หลอกลวงภาษาไทย</span>
        <span>ชุดข้อมูล: <strong>v3_ml.csv</strong> vs <strong>v4_balanced.csv</strong> &nbsp;|&nbsp; 6 ธันวาคม 2026</span>
      </div>
    </div>
  </section>

  <!-- SLIDE 2: NEW DATA & NORMALIZATION PIPELINE -->
  <section class="slide" data-title="ที่มาข้อมูลใหม่ &amp; การ Normalize">
    <div class="top-bar"></div>
    <div class="hdr">
      <div>
        <div class="hdr-tag">01 · Data Ingestion &amp; Normalization</div>
        <h1>ที่มาของข้อมูลใหม่ 2 ไฟล์ และขั้นตอนสร้างชุดข้อมูล ver.4</h1>
        <div class="hdr-sub">ทำความสะอาดด้วยมาตรฐานเดียวกับ SATI v2/v3 (ดึงจากไฟล์ดิบต้นฉบับทั้งหมด ไม่ได้ต่อยอดจาก ver.3 ที่ถูกตัดลดแล้ว)</div>
      </div>
      <div class="hdr-pill">สคริปต์: normalize_and_merge_new_data.py</div>
    </div>

    <div class="body">
      <div class="flow">
        <div class="flow-step">
          <div class="fs-hdr">1. ไฟล์ดิบใหม่ 2 ไฟล์</div>
          <div class="fs-body">
            <div class="big">353 แถว</div>
            <p><strong>data_5_12_2026.csv</strong> (OCR)</p>
            <p style="margin-bottom:6px;">• 124 แถว (<code>image_real_1000–1029</code>)</p>
            <p><strong>smsByNice.csv</strong> (SMS Exporter)</p>
            <p>• 229 แถว (ตัดหัวตาราง/แบนเนอร์แล้ว)</p>
          </div>
        </div>
        <div class="flow-arrow">→</div>

        <div class="flow-step">
          <div class="fs-hdr">2. คัดกรอง Noise &amp; ซ้ำ</div>
          <div class="fs-body">
            <div class="big" style="color:var(--red);">−112 แถว</div>
            <p>• <strong>77</strong> ข้อความซ้ำตรงตัว</p>
            <p>• <strong>21</strong> OCR UI / fragment ขาดตอน</p>
            <p>• <strong>6</strong> แชท MMS คุยกับ AI</p>
            <p>• <strong>4</strong> รวมแถว MMS AIS ID (11–15)</p>
            <p>• <strong>3</strong> <code>#ERROR!</code> &nbsp;|&nbsp; <strong>1</strong> OTP อังกฤษล้วน</p>
          </div>
        </div>
        <div class="flow-arrow">→</div>

        <div class="flow-step">
          <div class="fs-hdr">3. ชุดใหม่หลัง Normalize</div>
          <div class="fs-body">
            <div class="big">241 แถว</div>
            <p>• Normal (<code>0</code>): <strong>231 แถว</strong><br>
               &nbsp;&nbsp;(smsByNice 157 + OCR 74)</p>
            <p>• Scam (<code>1</code>): <strong>10 แถว</strong><br>
               &nbsp;&nbsp;(VAS ดูดวง/ข่าวเด่น <code>*236# *168# *451#</code>)</p>
            <p style="margin-top:4px;color:var(--teal-dark);font-weight:700;">ซ้ำของเดิมแค่ 5 → ใหม่สุทธิ +236</p>
          </div>
        </div>
        <div class="flow-arrow">→</div>

        <div class="flow-step teal-step">
          <div class="fs-hdr">4. รวมไฟล์ดิบ + บาลานซ์</div>
          <div class="fs-body">
            <div class="big">2,196 แถว</div>
            <p>รวม <code>Dataset Scamer SMS.xlsx</code><br>+ 2 ไฟล์ใหม่ → <strong>Zero Leakage</strong></p>
            <p style="margin-top:5px;">• Full merged: <strong>2,415 แถว</strong></p>
            <p>• Balanced 50/50: <strong>2,196 แถว</strong></p>
            <p>• เก็บ Scam จริงครบ <strong>100% (792)</strong></p>
          </div>
        </div>
      </div>

      <div class="grid-2" style="margin-top:4px;">
        <div class="card card-navy">
          <h3>กฎการทำความสะอาด &amp; Normalize (ผ่าน Hygiene Assertions 100%)</h3>
          <ul>
            <li>ล้างอักขระ OCR/Export: <code>&amp;gt;</code> → <code>&gt;</code>, ลบแท็ก <code>[image/png]</code>, ลบ <code>\\u200b</code> / <code>\\u0e00</code> / <code>\\xa0</code></li>
            <li>ล้าง Markdown bold <code>**...**</code> และ unescape <code>\\*</code> / <code>\\#</code> ในรหัส USSD, แก้ <code>ฃค</code> → <code>ขค</code></li>
            <li>สกัด <strong>25 Handcrafted Features</strong> จากข้อความก่อน Masking และปกปิด PII (<code>&lt;PHONE&gt;</code>, <code>&lt;ACCOUNT&gt;</code>, <code>&lt;OTP&gt;</code>, <code>&lt;URL&gt;</code>)</li>
            <li>จัดกลุ่ม <code>group_id</code> (4-gram Jaccard ≥ 0.72) → <strong>0 group / 0 skeleton overlap</strong> ข้าม split</li>
          </ul>
        </div>

        <div class="card card-teal">
          <h3>ไฟล์ใน <code>dataset/ver4/</code> (จัดระเบียบชื่อสั้นเหลือ 3 ไฟล์หลัก)</h3>
          <table class="data" style="margin-top:6px;">
            <thead>
              <tr>
                <th>ไฟล์</th>
                <th class="num">จำนวนแถว</th>
                <th class="num">Normal : Scam</th>
                <th>การใช้งาน</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td class="col-m">v4_new.csv</td>
                <td class="num">241</td>
                <td class="num">231 : 10</td>
                <td>เฉพาะ 2 ไฟล์ใหม่</td>
              </tr>
              <tr>
                <td class="col-m">v4_full.csv</td>
                <td class="num">2,415</td>
                <td class="num">1,173 : 1,242</td>
                <td>รวมทั้งหมด (ยังไม่ตัด)</td>
              </tr>
              <tr class="row-top">
                <td class="col-m teal">v4_balanced.csv</td>
                <td class="num strong">2,196</td>
                <td class="num strong teal">1,098 : 1,098</td>
                <td><strong>สมดุล 50/50 (ใช้หลัก)</strong></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="ftr">
      <span>SATI — Thai SMS Scam Detection (ver.4 vs ver.3 · Balanced 50/50)</span>
      <span>Slide 2 / 8</span>
    </div>
  </section>

  <!-- SLIDE 3: DATASET SIZE & COMPOSITION -->
  <section class="slide" data-title="โครงสร้างชุดข้อมูล 50/50">
    <div class="top-bar"></div>
    <div class="hdr">
      <div>
        <div class="hdr-tag">02 · Dataset Structure Comparison</div>
        <h1>โครงสร้างชุดข้อมูล Balanced 50/50: ver.3 vs ver.4</h1>
        <div class="hdr-sub">ข้อมูลจริงเพิ่มขึ้น +244 แถว (+18.2%) และลดสัดส่วนข้อมูลสังเคราะห์ลงจาก 34.5% เหลือ 27.9%</div>
      </div>
      <div class="hdr-pill">50.00% Normal : 50.00% Scam ทุก Split</div>
    </div>

    <div class="body">
      <div class="chart-box" style="height: 365px;">
        <img src="{chart_b64['01_dataset_size_v3_vs_v4.png']}" alt="Dataset Size v3 vs v4" />
      </div>

      <div class="grid-3">
        <div class="card card-teal">
          <h3>เก็บ Scam จริงครบ 100%</h3>
          <p>ใน <code>ver.3</code> ต้องตัด Scam จริงทิ้ง 113 แถว (เหลือ 670) เพื่อบาลานซ์กับ Normal แต่ใน <code>ver.4</code> ได้ Normal จริงเพิ่ม ทำให้<strong>เก็บ Scam จริงได้ครบทั้งหมด 792 แถว</strong></p>
        </div>
        <div class="card card-navy">
          <h3>สัดส่วนข้อมูลจริงสูงขึ้น</h3>
          <p>ข้อมูลจริงเพิ่มจาก <strong>65.5%</strong> (1,340 แถว) → <strong>72.1%</strong> (1,584 แถว) ส่วน Augmented ลดจาก <strong>706 → 612 แถว</strong> (อยู่ใน <code>train</code> เท่านั้น)</p>
        </div>
        <div class="card card-navy">
          <h3>ชุดประเมินผลใหญ่และน่าเชื่อถือขึ้น</h3>
          <p><code>val</code> (100% Real): 200 → <strong>238 แถว</strong> (+19%)<br>
             <code>test</code> (100% Real): 268 → <strong>316 แถว</strong> (+18%)<br>
             ทุก split สมดุล 50/50 และ <strong>Zero Leakage</strong></p>
        </div>
      </div>
    </div>

    <div class="ftr">
      <span>แหล่งข้อมูล: dataset/ver3/v3_ml.csv vs dataset/ver4/v4_balanced.csv</span>
      <span>Slide 3 / 8</span>
    </div>
  </section>

  <!-- SLIDE 4: 5-FOLD CV (COMBINED) -->
  <section class="slide" data-title="ผล 5-Fold CV (Combined)">
    <div class="top-bar"></div>
    <div class="hdr">
      <div>
        <div class="hdr-tag">03 · Stratified Group 5-Fold Cross-Validation</div>
        <h1>ผล 5-Fold CV เฉพาะชุด Combined (TF-IDF + 25 HF)</h1>
        <div class="hdr-sub">ประเมินบนข้อมูลจริงล้วน (<code>real_only</code>) | <code>seed = 42</code> | ตัดคำ PyThaiNLP <code>newmm</code> (1–2 gram) | ไม่มีการรั่วของ <code>group_id</code> ข้าม Fold</div>
      </div>
      <div class="hdr-pill">ver.4 ชนะครบ 5 / 5 โมเดล</div>
    </div>

    <div class="body">
      <div class="chart-box" style="height: 318px;">
        <img src="{chart_b64['02_cv5fold_f1_v3_vs_v4.png']}" alt="5-Fold CV F1 Combined" />
      </div>

      <table class="data">
        <thead>
          <tr>
            <th>โมเดล (Combined)</th>
            <th class="num">ver.3 Acc</th>
            <th class="num">ver.4 Acc</th>
            <th class="num">ver.3 F1 ± SD</th>
            <th class="num">ver.4 F1 ± SD</th>
            <th class="num">Δ F1</th>
            <th class="num">ver.4 Prec / Rec</th>
          </tr>
        </thead>
        <tbody>
          {TABLE_CV5}
        </tbody>
      </table>
    </div>

    <div class="ftr">
      <span>แหล่งข้อมูล: results/ver3/cv_5fold/cv_summary.csv &amp; results/ver4/cv_5fold/cv_summary.csv (scope = real_only)</span>
      <span>Slide 4 / 8</span>
    </div>
  </section>

  <!-- SLIDE 5: 3-SEED x 5-FOLD EXTRA (COMBINED) -->
  <section class="slide" data-title="ผล 3 Seeds × 5 Folds (AUC &amp; Brier)">
    <div class="top-bar"></div>
    <div class="hdr">
      <div>
        <div class="hdr-tag">04 · Multi-Seed Stability &amp; Probability Quality</div>
        <h1>ผลเฉลี่ย 3 Seeds × 5 Folds (15 Folds) — Combined</h1>
        <div class="hdr-sub">ทดสอบซ้ำด้วย 3 seeds (<code>42, 7, 2024</code>) วัดครบทั้ง F1-Score, ROC-AUC และ Brier Score บน <code>real_only</code></div>
      </div>
      <div class="hdr-pill">ดีขึ้น 5 / 5 ทุกตัวชี้วัด!</div>
    </div>

    <div class="body">
      <div class="chart-box" style="height: 302px;">
        <img src="{chart_b64['03_3seeds_f1_auc_brier_v3_vs_v4.png']}" alt="3-Seed F1 AUC Brier Combined" />
      </div>

      <table class="data">
        <thead>
          <tr>
            <th>โมเดล (Combined)</th>
            <th class="num">ver.3 F1</th>
            <th class="num">ver.4 F1 (Δ)</th>
            <th class="num">ver.3 AUC</th>
            <th class="num">ver.4 AUC (Δ)</th>
            <th class="num">ver.3 Brier</th>
            <th class="num">ver.4 Brier (Δ) ↓</th>
          </tr>
        </thead>
        <tbody>
          {TABLE_EX3}
        </tbody>
      </table>

      <div class="card card-teal" style="padding:8px 14px;">
        <p><strong style="color:var(--teal-dark);">จุดเด่นสำคัญ:</strong> ทุกโมเดลบน <code>ver.4</code> มี <strong>F1 เพิ่มขึ้น +0.53% ถึง +1.31%</strong>, <strong>ROC-AUC สูงขึ้นทุกตัว</strong> (สูงสุด <code>Random Forest 0.9835</code>) และ <strong>Brier Score ลดลงทุกตัว</strong> (ต่ำสุด <code>XGBoost 0.0480</code>) แปลว่าค่า % ความเสี่ยงที่ส่งให้ผู้ใช้แม่นยำขึ้นจริง</p>
      </div>
    </div>

    <div class="ftr">
      <span>แหล่งข้อมูล: results/ver3/cv_3seeds_extra/summary_real_only.csv &amp; results/ver4/cv_3seeds_extra/summary_real_only.csv</span>
      <span>Slide 5 / 8</span>
    </div>
  </section>

  <!-- SLIDE 6: HOLD-OUT TEST & CONFUSION MATRIX -->
  <section class="slide" data-title="ผล Hold-out Test &amp; Confusion Matrix">
    <div class="top-bar"></div>
    <div class="hdr">
      <div>
        <div class="hdr-tag">05 · Hold-out Test &amp; Error Breakdown</div>
        <h1>ผล Hold-out Test จริง (ก่อนจูน) และ Confusion Matrix — Combined</h1>
        <div class="hdr-sub">ประเมิน <code>train → test</code> บนข้อมูลจริง 100% สมดุล 50/50 (<code>ver.3: N=268</code> vs <code>ver.4: N=316</code>)</div>
      </div>
      <div class="hdr-pill">Hold-out ชนะ 4 / 5 โมเดล</div>
    </div>

    <div class="body">
      <div class="chart-box" style="height: 315px;">
        <img src="{chart_b64['04_holdout_and_delta_v3_vs_v4.png']}" alt="Hold-out Test F1 and Delta Combined" />
      </div>

      <div class="grid-3">
        <div class="card">
          <h3>OOF Confusion Matrix — ver.3 (XGBoost)</h3>
          <p style="font-size:11px;margin-bottom:5px;">ข้อมูลจริง <code>N = 1,340</code> (670 : 670)</p>
          <table class="cm">
            <thead><tr><th>จริง \\ ทาย</th><th>Normal</th><th>Scam</th></tr></thead>
            <tbody>
              <tr><th>Normal (670)</th><td class="cm-ok">{tn3}</td><td class="cm-err">FP: {fp3}</td></tr>
              <tr><th>Scam (670)</th><td class="cm-err">FN: {fn3}</td><td class="cm-ok">{tp3}</td></tr>
            </tbody>
          </table>
          <p style="font-size:11px;margin-top:5px;">Recall Scam = <strong>{tp3/(tp3+fn3)*100:.2f}%</strong></p>
        </div>

        <div class="card card-teal">
          <h3>OOF Confusion Matrix — ver.4 (XGBoost)</h3>
          <p style="font-size:11px;margin-bottom:5px;">ข้อมูลจริง <code>N = 1,584</code> (792 : 792)</p>
          <table class="cm">
            <thead><tr><th>จริง \\ ทาย</th><th>Normal</th><th>Scam</th></tr></thead>
            <tbody>
              <tr><th>Normal (792)</th><td class="cm-ok">{tn4}</td><td class="cm-err">FP: {fp4}</td></tr>
              <tr><th>Scam (792)</th><td class="cm-err">FN: {fn4}</td><td class="cm-ok">{tp4}</td></tr>
            </tbody>
          </table>
          <p style="font-size:11px;margin-top:5px;color:var(--teal-dark);">Recall Scam = <strong>{tp4/(tp4+fn4)*100:.2f}%</strong> (Scam +122 แต่ FN คงที่ <strong>{fn4}</strong>!)</p>
        </div>

        <div class="card card-navy">
          <h3>ไฮไลต์ Hold-out Test (Default)</h3>
          <ul>
            <li><strong>Linear SVM:</strong> {svm_ho_v3:.2f}% → <strong>{svm_ho_v4:.2f}%</strong> <span class="badge-up">{svm_ho_v4-svm_ho_v3:+.2f}%</span></li>
            <li><strong>Random Forest:</strong> {rf_ho_v3:.2f}% → <strong>{rf_ho_v4:.2f}%</strong> <span class="badge-up">{rf_ho_v4-rf_ho_v3:+.2f}%</span></li>
            <li><strong>XGBoost:</strong> {xgb_ho_v3:.2f}% → <strong>{xgb_ho_v4:.2f}%</strong> <span class="badge-up">{xgb_ho_v4-xgb_ho_v3:+.2f}%</span></li>
            <li>ทั้ง SVM และ RF ลดจำนวน Scam หลุด (FN) บน test ได้เกือบครึ่ง (13→<strong>7</strong> และ 14→<strong>8</strong>)</li>
          </ul>
        </div>
      </div>
    </div>

    <div class="ftr">
      <span>หมายเหตุ: ผล Hold-out นี้ใช้ค่า Hyperparameter เริ่มต้น (ยังไม่ได้จูนบนชุด val ของ ver.4)</span>
      <span>Slide 6 / 8</span>
    </div>
  </section>

  <!-- SLIDE 7: PER-SOURCE, CALIBRATION & RISK BANDS -->
  <section class="slide" data-title="รายแหล่งข้อมูล, Calibration &amp; 3 สี">
    <div class="top-bar"></div>
    <div class="hdr">
      <div>
        <div class="hdr-tag">06 · Deep-Dive Diagnostics (XGBoost Combined)</div>
        <h1>วิเคราะห์รายแหล่งข้อมูล, Calibration และเกณฑ์ความเสี่ยง 3 สี</h1>
        <div class="hdr-sub">ประเมินจาก Out-of-Fold Probability เฉลี่ย 3 Seeds บนข้อมูลจริงทั้งหมด (<code>ver.3: 1,340</code> vs <code>ver.4: 1,584</code>)</div>
      </div>
      <div class="hdr-pill">โซนเขียวหลุด Scam เพียง 3.1%</div>
    </div>

    <div class="body">
      <div class="chart-box" style="height: 365px;">
        <img src="{chart_b64['05_source_calibration_risk_v3_vs_v4.png']}" alt="Per-source accuracy calibration and risk bands" />
      </div>

      <div class="grid-3">
        <div class="card card-teal">
          <h3>แม่นยำขึ้นทุกแหล่งข้อมูล</h3>
          <p>• <code>research_curated</code>: 96.43% → <strong>97.20%</strong><br>
             • <code>real_sms_export</code> (ใหม่): <strong>96.34%</strong><br>
             • <code>real_ocr</code> (+ข้อมูลใหม่): 94.32% → <strong>94.98%</strong><br>
             • <code>public_github</code>: 92.52% → <strong>92.83%</strong></p>
        </div>
        <div class="card card-navy">
          <h3>Calibration แนบเส้น Ideal มากขึ้น</h3>
          <p>ค่า <strong>Brier Score</strong> ลดจาก <code>0.0520</code> → <strong><code>0.0480</code></strong> โดยช่วง <code>0.0–0.1</code> (687 แถว) มี Scam จริงแค่ <strong>2.2%</strong> และช่วง <code>0.9–1.0</code> (687 แถว) เป็น Scam จริงถึง <strong>96.5%</strong></p>
        </div>
        <div class="card card-amber">
          <h3>เกณฑ์ 3 สี (0.20 / 0.80) คมชัดขึ้น</h3>
          <p>• <strong style="color:var(--green);">เขียว (&lt;20%):</strong> 731 แถว (Scam 3.2% → <strong>3.1%</strong>)<br>
             • <strong style="color:var(--amber);">เหลือง (20–80%):</strong> 116 แถว (ก้ำกึ่ง <strong>51.7%</strong>)<br>
             • <strong style="color:var(--red);">แดง (≥80%):</strong> 737 แถว (Scam 95.9% → <strong>96.2%</strong>)</p>
        </div>
      </div>
    </div>

    <div class="ftr">
      <span>แหล่งข้อมูล: results/ver4/cv_3seeds_extra/{{per_source, calibration_bins, risk_levels}}.csv</span>
      <span>Slide 7 / 8</span>
    </div>
  </section>

  <!-- SLIDE 8: CONCLUSIONS & NEXT STEPS -->
  <section class="slide" data-title="สรุปผล &amp; แผนขั้นถัดไป">
    <div class="top-bar"></div>
    <div class="hdr">
      <div>
        <div class="hdr-tag">07 · Key Takeaways &amp; Roadmap</div>
        <h1>สรุปผลการเปรียบเทียบและแผนดำเนินงานขั้นถัดไป</h1>
        <div class="hdr-sub">ข้อสรุปสำหรับการเลือกใช้ชุดข้อมูล <code>ver.4 (v4_balanced.csv)</code> และแนวทางพัฒนาต่อของระบบ SATI</div>
      </div>
      <div class="hdr-pill">แนะนำใช้ ver.4 แทน ver.3</div>
    </div>

    <div class="body" style="justify-content: space-between;">
      <div class="grid-2" style="gap:18px;">
        <div class="card card-teal" style="padding:18px 20px;">
          <h3 style="font-size:15.5px;margin-bottom:8px;">สรุปเหตุผลที่ควรใช้ ver.4 (Balanced 50/50)</h3>
          <ul style="font-size:13.2px;">
            <li style="margin-bottom:7px;"><strong>ข้อมูลจริงเพิ่มขึ้น +18.2%</strong> (1,340 → <strong>1,584 แถว</strong>) เก็บข้อความ Scam จริงได้ครบ 100% (792 แถว) และลดการพึ่งพาข้อมูลสังเคราะห์ลงเหลือ 27.9%</li>
            <li style="margin-bottom:7px;"><strong>Combined ชนะครบ 5/5 โมเดล</strong> ทั้งใน 5-Fold CV (<strong>+0.18% ถึง +1.53%</strong>) และ 3 Seeds × 5 Folds (<strong>+0.53% ถึง +1.31%</strong>)</li>
            <li style="margin-bottom:7px;"><strong>คุณภาพความน่าจะเป็นดีขึ้น 100%</strong> (ROC-AUC และ Brier Score ดีขึ้นครบทั้ง 5 โมเดล) รองรับระบบเตือนภัยแบบ % และเกณฑ์ 3 สีได้น่าเชื่อถือกว่าเดิม</li>
            <li><strong>แม่นยำสูงบนข้อมูลจริงจากมือถือ</strong> (<code>real_sms_export</code> <strong>96.34%</strong>, <code>real_ocr</code> <strong>94.98%</strong>) และ Recall Scam รวมดีขึ้นเป็น <strong>94.95%</strong> โดยจำนวน FN ไม่เพิ่ม</li>
          </ul>
        </div>

        <div class="card card-navy" style="padding:18px 20px;">
          <h3 style="font-size:15.5px;margin-bottom:8px;">โมเดลเด่นสำหรับชุด Combined (TF-IDF + 25 HF)</h3>
          <table class="data" style="margin-top:6px;">
            <thead>
              <tr>
                <th>โมเดล</th>
                <th class="num">5-Fold F1</th>
                <th class="num">3-Seed F1</th>
                <th class="num">Hold-out F1</th>
                <th>จุดเด่น</th>
              </tr>
            </thead>
            <tbody>
              <tr class="row-top">
                <td class="col-m teal">XGBoost</td>
                <td class="num strong">94.38%</td>
                <td class="num strong">94.19%</td>
                <td class="num">92.95%</td>
                <td>CV &amp; Brier ดีที่สุด (0.0480)</td>
              </tr>
              <tr>
                <td class="col-m">Linear SVM</td>
                <td class="num strong">94.35%</td>
                <td class="num">93.65%</td>
                <td class="num strong">94.38%</td>
                <td>SD นิ่งที่สุด (±0.67%), Hold-out สูงสุด</td>
              </tr>
              <tr>
                <td class="col-m">Random Forest</td>
                <td class="num">93.71%</td>
                <td class="num">93.98%</td>
                <td class="num strong">94.34%</td>
                <td>AUC สูงสุด (0.9835), Hold-out +3.43%</td>
              </tr>
            </tbody>
          </table>
          <p style="margin-top:10px;font-size:12px;"><em>หมายเหตุ: ในการทดลอง <code>ver.3</code> หลังจูน Hyperparameter บน <code>val</code> ค่า F1 ของ Combined (SVM/RF/LR) พุ่งขึ้นอีก +2.7% ถึง +5.0% จึงควรจูนบน <code>ver.4</code> เป็นขั้นถัดไป</em></p>
        </div>
      </div>

      <div class="grid-4" style="margin-top:6px;">
        <div class="card" style="border-top:3px solid var(--teal);">
          <div style="font-size:11px;font-weight:700;color:var(--teal);">STEP 1 · ลำดับถัดไป</div>
          <h3 style="margin-top:3px;">จูน Hyperparameter</h3>
          <p>รัน <code>run_sati_tune_val.py</code> บน <code>v4_balanced.csv</code> (<code>val=238</code>) แล้ววัดผลครั้งเดียวบน <code>test=316</code></p>
        </div>
        <div class="card" style="border-top:3px solid var(--blue);">
          <div style="font-size:11px;font-weight:700;color:var(--blue);">STEP 2 · เพิ่ม Scam จริง</div>
          <h3 style="margin-top:3px;">เก็บ SMS หลอกลวงเพิ่ม</h3>
          <p>ชุดใหม่รอบนี้ได้ Normal 231 / Scam 10 หากได้ Scam จริงเพิ่มจะช่วยขยายขนาดชุด 50/50 ได้ทันที</p>
        </div>
        <div class="card" style="border-top:3px solid var(--amber);">
          <div style="font-size:11px;font-weight:700;color:var(--amber);">STEP 3 · ยืนยันป้ายกำกับ</div>
          <h3 style="margin-top:3px;">Second Review &amp; Kappa</h3>
          <p>ตรวจซ้ำแถวกำกวม (เช่น VAS trial notice) และคำนวณ Cohen&apos;s κ ≥ 0.80 เพื่อใส่ในเล่มโครงงาน</p>
        </div>
        <div class="card" style="border-top:3px solid var(--navy);">
          <div style="font-size:11px;font-weight:700;color:var(--navy);">STEP 4 · ส่งมอบ &amp; เอกสาร</div>
          <h3 style="margin-top:3px;">อัปเดต Git &amp; SATI_docs</h3>
          <p>Push ผล <code>results/ver4/</code> + สไลด์นี้ขึ้น GitHub และอัปเดตเว็บเอกสาร <code>SATI_docs</code></p>
        </div>
      </div>

      <div style="background:var(--navy);color:#E2E8F0;border-radius:9px;padding:12px 20px;display:flex;justify-content:space-between;align-items:center;font-size:12.5px;">
        <span><strong>คำสั่งจูน ver.4 ทันที:</strong> <code style="color:#5EEAD4;margin-left:6px;">.\\.venv\\Scripts\\python.exe -X utf8 .\\scripts\\run_sati_tune_val.py --data dataset\\ver4\\v4_balanced.csv --out results\\ver4\\val_tuned</code></span>
        <span style="color:#94A3B8;">SATI Project · 2026</span>
      </div>
    </div>

    <div class="ftr">
      <span>รายงานฉบับเต็ม: reports/SATI_cv_results_v4.md &nbsp;|&nbsp; กราฟ: results/ver4/charts/</span>
      <span>Slide 8 / 8</span>
    </div>
  </section>

</div>

<!-- Slide Overview Modal -->
<div id="overview">
  <div style="max-width:1180px;margin:0 auto 16px auto;display:flex;justify-content:space-between;align-items:center;color:#F8FAFC;">
    <h2 style="font-size:18px;">เลือกหน้าสไลด์ (Slide Overview)</h2>
    <button class="tb-btn" onclick="toggleOverview()">ปิด (ESC)</button>
  </div>
  <div class="ov-grid" id="ov-grid"></div>
</div>

<!-- Bottom Interactive Toolbar -->
<div id="toolbar">
  <div class="tb-group">
    <strong style="color:#5EEAD4;">SATI</strong>
    <span style="color:#94A3B8;font-size:12px;">ver.4 vs ver.3 · Balanced 50/50 (Combined)</span>
  </div>
  <div class="tb-group">
    <button class="tb-btn" onclick="prevSlide()">← ก่อนหน้า</button>
    <span id="counter" style="min-width:64px;text-align:center;font-variant-numeric:tabular-nums;font-weight:700;">1 / 8</span>
    <div id="progress-wrap"><div id="progress-bar" style="width:12.5%;"></div></div>
    <button class="tb-btn" onclick="nextSlide()">ถัดไป →</button>
  </div>
  <div class="tb-group">
    <button class="tb-btn" onclick="toggleOverview()">สารบัญ (O)</button>
    <button class="tb-btn" onclick="toggleFull()">เต็มจอ (F)</button>
    <button class="tb-btn primary" onclick="window.print()">พิมพ์ / PDF</button>
  </div>
</div>

<script>
  const slides = Array.from(document.querySelectorAll(".slide"));
  const counter = document.getElementById("counter");
  const bar = document.getElementById("progress-bar");
  const stage = document.getElementById("stage");
  const overview = document.getElementById("overview");
  const ovGrid = document.getElementById("ov-grid");
  let idx = 0;

  function scaleSlides() {{
    const sw = stage.clientWidth - 24;
    const sh = stage.clientHeight - 24;
    const s = Math.min(sw / 1280, sh / 720, 1.35);
    slides.forEach(el => {{ el.style.transform = `scale(${{s}})`; }});
  }}

  function show(n) {{
    idx = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((el, i) => el.classList.toggle("active", i === idx));
    counter.textContent = `${{idx + 1}} / ${{slides.length}}`;
    bar.style.width = `${{((idx + 1) / slides.length) * 100}}%`;
    document.querySelectorAll(".ov-item").forEach((el, i) => el.classList.toggle("current", i === idx));
    history.replaceState(null, "", `#${{idx + 1}}`);
  }}

  function nextSlide() {{ show(idx + 1); }}
  function prevSlide() {{ show(idx - 1); }}

  function toggleOverview() {{ overview.classList.toggle("open"); }}
  function toggleFull() {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  }}

  // Build overview items
  slides.forEach((el, i) => {{
    const div = document.createElement("div");
    div.className = "ov-item" + (i === 0 ? " current" : "");
    div.innerHTML = `<div class="ov-num">SLIDE ${{i + 1}} / ${{slides.length}}</div><div class="ov-title">${{el.dataset.title || ""}}</div>`;
    div.onclick = () => {{ show(i); toggleOverview(); }};
    ovGrid.appendChild(div);
  }});

  document.addEventListener("keydown", e => {{
    if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") {{ e.preventDefault(); nextSlide(); }}
    else if (e.key === "ArrowLeft" || e.key === "PageUp") {{ e.preventDefault(); prevSlide(); }}
    else if (e.key === "Home") show(0);
    else if (e.key === "End") show(slides.length - 1);
    else if (e.key.toLowerCase() === "o") toggleOverview();
    else if (e.key.toLowerCase() === "f") toggleFull();
    else if (e.key === "Escape") overview.classList.remove("open");
  }});

  window.addEventListener("resize", scaleSlides);
  const hashNum = parseInt(location.hash.replace("#", ""), 10);
  if (!isNaN(hashNum) && hashNum >= 1 && hashNum <= slides.length) idx = hashNum - 1;
  show(idx);
  scaleSlides();
</script>
</body>
</html>
"""

HTML_OUT.write_text(HTML, encoding="utf-8")
print(f"Saved HTML: {HTML_OUT} ({HTML_OUT.stat().st_size:,} bytes)")

# Export PDF via Chrome or Edge headless
browsers = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]
browser = next((b for b in browsers if b.exists()), None)
if browser:
    file_url = HTML_OUT.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode == 0 and PDF_OUT.exists():
        print(f"Saved PDF : {PDF_OUT} ({PDF_OUT.stat().st_size:,} bytes) via {browser.name}")
    else:
        print("PDF export failed:", res.returncode, res.stderr)
else:
    print("No Chrome/Edge found; skipped PDF export.")
