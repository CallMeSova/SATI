#!/usr/bin/env python3
"""SATI (ver.3): สร้างกราฟและสไลด์เปรียบเทียบผล ก่อนจูน vs หลังจูน Hyperparameter บนชุด val (6 หน้า)
โฟลเดอร์แยก: d:/SATI/ver3_val_tuning_slides/
อ่านตัวเลขจริงทั้งหมดจาก cv_results_v3_tuned/
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TUNED = ROOT / "results/ver3/val_tuned"
CH = HERE / "charts"
CH.mkdir(exist_ok=True, parents=True)

val_df = pd.read_csv(TUNED / "val_best_params.csv")
test_df = pd.read_csv(TUNED / "test_final_comparison.csv")
risk_df = pd.read_csv(TUNED / "val_vs_test_risk_bands.csv")

# SATI Color Palette
NAVY   = "#1E293B"
BLUE   = "#2563EB"
INDIGO = "#4F46E5"
TEAL   = "#0D9488"
GREEN  = "#16A34A"
AMBER  = "#D97706"
RED    = "#DC2626"
SLATE  = "#475569"
GREY   = "#94A3B8"
BORDER = "#CBD5E1"
LIGHT  = "#F8FAFC"
SOFT_B = "#EFF6FF"
SOFT_T = "#F0FDFA"
SOFT_G = "#F0FDF4"
SOFT_A = "#FFFBEB"
SOFT_R = "#FEF2F2"

C_DEF   = "#64748B"  # Default (before tuning)
C_TUN   = "#2563EB"  # Tuned (train -> test)
C_REFIT = "#0D9488"  # Tuned Refit (train+val -> test)

plt.rcParams.update({
    "font.family": "Tahoma",
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11.0,
    "axes.edgecolor": BORDER,
})
W, H = 12.8, 5.1


def save(fig, name):
    fig.savefig(CH / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


MODELS = ["Logistic Regression", "Random Forest", "Linear SVM", "Multinomial NB", "XGBoost"]
SHORT  = ["LogReg", "Random\nForest", "Linear\nSVM", "Multi.\nNB", "XGBoost"]
FSETS  = [
    ("tfidf", "TF-IDF อย่างเดียว (Context)"),
    ("combined", "TF-IDF + 25 HF (Combined)"),
    ("hf", "Handcrafted 25 ตัว (Content)"),
]


# ==============================================================================
# CHART 1: VAL SET (N=200) — Before vs After Tuning F1
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(W, H), sharey=True)

for ax, (fcode, ftitle) in zip(axes, FSETS):
    sub = val_df[val_df.feat_set == fcode].set_index("model").loc[MODELS]
    x = np.arange(len(MODELS))
    w = 0.36
    y_def = sub["default_val_f1"].values * 100
    y_tun = sub["tuned_val_f1"].values * 100
    gains = sub["val_f1_gain"].values * 100

    b1 = ax.bar(x - w/2, y_def, w, color=C_DEF, label="ก่อนจูน (Default)")
    b2 = ax.bar(x + w/2, y_tun, w, color=C_TUN, label="หลังจูนบน val (Tuned)")

    for i in range(len(MODELS)):
        ax.text(x[i] - w/2, y_def[i] + 0.35, f"{y_def[i]:.1f}", ha="center", va="bottom",
                fontsize=7.8, color=SLATE)
        ax.text(x[i] + w/2, y_tun[i] + 0.35, f"{y_tun[i]:.1f}\n(+{gains[i]:.1f})", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=9.0)
    ax.set_ylim(75, 98.5)
    ax.set_title(ftitle, fontweight="bold", color=NAVY, pad=10, fontsize=11)
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("F1-Score บนชุด val (N=200, %)", fontweight="bold", color=NAVY)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.2)
save(fig, "01_val_before_after.png")


# ==============================================================================
# CHART 2: UNTOUCHED TEST SET (N=268) — Default vs Tuned vs Tuned Refit (train+val)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(W, H), sharey=True)

for ax, (fcode, ftitle) in zip(axes, FSETS):
    sub = test_df[test_df.feat_set == fcode]
    piv = sub.pivot(index="model", columns="setting", values="f1").loc[MODELS] * 100
    x = np.arange(len(MODELS))
    w = 0.26

    y1 = piv["default_train_to_test"].values
    y2 = piv["tuned_train_to_test"].values
    y3 = piv["tuned_refit_trainval_to_test"].values

    ax.bar(x - w, y1, w, color=C_DEF, label="ก่อนจูน: Default (train → test)")
    ax.bar(x,     y2, w, color=C_TUN, label="หลังจูน: Tuned (train → test)")
    ax.bar(x + w, y3, w, color=C_REFIT, label="หลังจูน + Refit (train+val → test)")

    for i in range(len(MODELS)):
        ax.text(x[i] - w, y1[i] + 0.3, f"{y1[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color=SLATE)
        ax.text(x[i],     y2[i] + 0.3, f"{y2[i]:.1f}", ha="center", va="bottom", fontsize=6.9, color=BLUE)
        diff = y3[i] - y1[i]
        col_t = GREEN if diff >= 1.5 else (TEAL if diff >= 0 else RED)
        sign = "+" if diff >= 0 else ""
        ax.text(x[i] + w, y3[i] + 0.3, f"{y3[i]:.1f}\n({sign}{diff:.1f})", ha="center", va="bottom",
                fontsize=6.9, fontweight="bold", color=col_t)

    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=9.0)
    ax.set_ylim(74, 100.5)
    ax.set_title(ftitle, fontweight="bold", color=NAVY, pad=10, fontsize=11)
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("F1-Score บนชุด test จริง (N=268, %)", fontweight="bold", color=NAVY)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=9.8)
fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.2)
save(fig, "02_test_before_after_f1.png")


# ==============================================================================
# CHART 3: FP / FN Error Reduction & Brier / AUC Improvement on Test Set (N=268)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.18, 1.0]})

focus_pairs = [
    ("tfidf", "Logistic Regression", "TF-IDF\nLogReg"),
    ("tfidf", "Random Forest", "TF-IDF\nRF"),
    ("tfidf", "Linear SVM", "TF-IDF\nLinear SVM"),
    ("combined", "Linear SVM", "Combined\nLinear SVM"),
    ("combined", "Random Forest", "Combined\nRF"),
    ("combined", "Logistic Regression", "Combined\nLogReg"),
]

x = np.arange(len(focus_pairs))
w = 0.34

fp_def, fn_def, fp_ref, fn_ref = [], [], [], []
brier_def, brier_ref, auc_def, auc_ref = [], [], [], []

for fcode, mname, _ in focus_pairs:
    r_d = test_df[(test_df.feat_set == fcode) & (test_df.model == mname) & (test_df.setting == "default_train_to_test")].iloc[0]
    r_r = test_df[(test_df.feat_set == fcode) & (test_df.model == mname) & (test_df.setting == "tuned_refit_trainval_to_test")].iloc[0]
    fp_def.append(int(r_d.FP)); fn_def.append(int(r_d.FN))
    fp_ref.append(int(r_r.FP)); fn_ref.append(int(r_r.FN))
    brier_def.append(r_d.brier); brier_ref.append(r_r.brier)
    auc_def.append(r_d.auc); auc_ref.append(r_r.auc)

# Left: Stacked FP + FN count (lower is better!)
ax1.bar(x - w/2, fp_def, w, color="#CBD5E1", edgecolor=SLATE, lw=0.8, label="ก่อนจูน: FP (จับผิด Normal)")
ax1.bar(x - w/2, fn_def, w, bottom=fp_def, color="#FCA5A5", edgecolor=RED, lw=0.8, label="ก่อนจูน: FN (Scam หลุด)")
ax1.bar(x + w/2, fp_ref, w, color="#93C5FD", edgecolor=BLUE, lw=0.8, label="หลังจูน Refit: FP")
ax1.bar(x + w/2, fn_ref, w, bottom=fp_ref, color=RED, edgecolor=NAVY, lw=0.8, label="หลังจูน Refit: FN (Scam หลุด)")

for i in range(len(focus_pairs)):
    tot_d = fp_def[i] + fn_def[i]
    tot_r = fp_ref[i] + fn_ref[i]
    ax1.text(x[i] - w/2, tot_d + 0.5, f"{tot_d}\n({fp_def[i]}/{fn_def[i]})", ha="center", va="bottom",
             fontsize=7.6, color=SLATE)
    col_e = GREEN if tot_r < tot_d else AMBER
    ax1.text(x[i] + w/2, tot_r + 0.5, f"{tot_r}\n({fp_ref[i]}/{fn_ref[i]})", ha="center", va="bottom",
             fontsize=7.8, fontweight="bold", color=col_e)

ax1.set_xticks(x)
ax1.set_xticklabels([p[2] for p in focus_pairs], fontsize=8.8)
ax1.set_ylim(0, 34)
ax1.set_ylabel("จำนวนข้อความที่ทายผิด (FP + FN จาก 268 แถว)", fontweight="bold", color=NAVY)
ax1.set_title("จำนวนทายผิดรวม (FP/FN) — ยิ่งต่ำยิ่งดี", fontweight="bold", color=NAVY, pad=12)
ax1.grid(axis="y", alpha=0.25)
ax1.legend(loc="upper left", frameon=True, fontsize=8.0, ncol=2)

# Right: Brier Score & ROC-AUC comparison (horizontal paired bars for Brier, AUC label beside)
y = np.arange(len(focus_pairs))
h = 0.34
ax2.barh(y - h/2, brier_def, h, color=C_DEF, label="ก่อนจูน (Default Brier)")
ax2.barh(y + h/2, brier_ref, h, color=C_REFIT, label="หลังจูน Refit (Tuned Brier)")

for i in range(len(focus_pairs)):
    ax2.text(brier_def[i] + 0.002, y[i] - h/2, f"{brier_def[i]:.4f}  (AUC {auc_def[i]:.4f})",
             va="center", fontsize=8.0, color=SLATE)
    ax2.text(brier_ref[i] + 0.002, y[i] + h/2, f"{brier_ref[i]:.4f}  (AUC {auc_ref[i]:.4f})",
             va="center", fontsize=8.2, fontweight="bold", color=TEAL)

ax2.set_yticks(y)
ax2.set_yticklabels([p[2].replace("\n", " ") for p in focus_pairs], fontsize=8.8)
ax2.invert_yaxis()
ax2.set_xlim(0, 0.215)
ax2.set_xlabel("Brier Score (ยิ่งต่ำยิ่งดี)  +  ROC-AUC", fontweight="bold", color=NAVY)
ax2.set_title("ความแม่นของค่า % (Brier) & การแยกแยะ (AUC)", fontweight="bold", color=NAVY, pad=12)
ax2.grid(axis="x", alpha=0.25)
ax2.legend(loc="lower right", frameon=True, fontsize=8.4)

fig.tight_layout(w_pad=2.2)
save(fig, "03_test_fp_fn_auc_brier.png")

print("Generated 3 charts in:", CH)


# ==============================================================================
# BUILD POWERPOINT DECK (6 SLIDES, 16:9 WIDESCREEN)
# ==============================================================================
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]
FONT = "Tahoma"
TOTAL_SLIDES = 6


def rgb(hx):
    hx = hx.lstrip("#")
    return RGBColor(int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


def rect(slide, x, y, w, h, color, border_color=None, border_pt=1.0):
    s = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(color)
    if border_color:
        s.line.color.rgb = rgb(border_color)
        s.line.width = Pt(border_pt)
    else:
        s.line.fill.background()
    return s


def tb(slide, x, y, w, h, text, size=14.5, bold=False, color=NAVY,
       align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=3):
    box_s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box_s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
        r.font.name = FONT
        p.space_after = Pt(space_after)
    return box_s


def add_header_footer(s, title, tag, ref_text):
    num = len(prs.slides)
    rect(s, 0, 0, 13.333, 0.12, BLUE)
    tb(s, 0.55, 0.24, 10.5, 0.62, title, 22.5, True, NAVY, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    if tag:
        rect(s, 11.15, 0.28, 1.63, 0.40, SOFT_B, border_color=BLUE, border_pt=1.0)
        tb(s, 11.15, 0.28, 1.63, 0.40, tag, 12, True, BLUE, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, space_after=0)
    tb(s, 0.55, 7.08, 11.1, 0.30, f"อ้างอิง: {ref_text}", 10.0, False, SLATE, space_after=0)
    tb(s, 11.75, 7.08, 1.03, 0.30, f"{num} / {TOTAL_SLIDES}", 10.5, True, GREY, PP_ALIGN.RIGHT, space_after=0)


def visual_slide(title, img, caption_lines, ref_text, tag=None):
    s = prs.slides.add_slide(blank)
    add_header_footer(s, title, tag, ref_text)

    s.shapes.add_picture(str(CH / img), Inches(0.55), Inches(0.98), height=Inches(4.72))
    pic = s.shapes[-1]
    if pic.width > Inches(12.25):
        ratio = Inches(12.25) / pic.width
        pic.width = Inches(12.25)
        pic.height = int(pic.height * ratio)
    pic.left = int((prs.slide_width - pic.width) / 2)
    pic.top = int(Inches(0.98) + (Inches(4.74) - pic.height) / 2)

    rect(s, 0.55, 5.82, 12.23, 1.15, LIGHT, border_color=BORDER, border_pt=0.75)
    rect(s, 0.55, 5.82, 0.10, 1.15, BLUE)
    tb(s, 0.78, 5.86, 11.88, 1.07, caption_lines, 13.6, False, NAVY, anchor=MSO_ANCHOR.MIDDLE, space_after=4)
    return s


# ==============================================================================
# SLIDE 1: COVER
# ==============================================================================
s = prs.slides.add_slide(blank)
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0, 0, 0.22, 7.5, BLUE)
rect(s, 0.85, 3.55, 2.8, 0.08, AMBER)

rect(s, 0.85, 1.00, 5.10, 0.42, BLUE)
tb(s, 0.85, 1.00, 5.10, 0.42, "SATI VER.3  •  BEFORE vs AFTER HYPERPARAMETER TUNING", 11.2, True, "#FFFFFF", PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, space_after=0)

tb(s, 0.85, 1.65, 11.7, 1.75, "เปรียบเทียบผลก่อน–หลังจูนบนชุด val\nและผลสอบจริงบน test (ver.3)", 39, True, "#FFFFFF", space_after=6)
tb(s, 0.85, 3.82, 11.6, 1.25, [
    "จูน Hyperparameter ครบ 5 โมเดล × 3 ชุดฟีเจอร์ (540 trials) บนชุด val (200 แถว) โดยไม่แตะ test",
    "จากนั้นทดสอบครั้งสุดท้ายบนชุด test จริง (268 แถว, 50/50) เทียบ Default vs Tuned vs Refit (train+val)",
], 18.5, False, "#CBD5E1", space_after=6)

pills = [
    ("Combined ปลดล็อกสูงสุด", "LogReg +5.03%  |  SVM +2.72%", TEAL),
    ("สถิติใหม่บน test (N=268)", "F1 95.56% (TF-IDF LogReg C=20)", GREEN),
    ("Scam หลุดต่ำสุด (FN)", "เหลือแค่ 2 / 134 (RF TF-IDF)", AMBER),
]
for i, (h_txt, b_txt, col) in enumerate(pills):
    px = 0.85 + i * 3.95
    rect(s, px, 5.30, 3.72, 0.96, "#0F172A", border_color=col, border_pt=1.5)
    rect(s, px, 5.30, 0.10, 0.96, col)
    tb(s, px + 0.22, 5.37, 3.40, 0.34, h_txt, 12.0, True, "#E2E8F0", space_after=0)
    tb(s, px + 0.22, 5.75, 3.42, 0.40, b_txt, 12.4, True, "#FFFFFF", space_after=0)

tb(s, 0.85, 6.62, 11.6, 0.45,
   "สคริปต์: run_sati_tune_val.py  |  ชุดข้อมูล: dataset/ver3/sati_dataset_ml_ready_v3.csv  |  ผลดิบ: cv_results_v3_tuned/",
   11.5, False, "#94A3B8", space_after=0)


# ==============================================================================
# SLIDE 2: EXECUTIVE SUMMARY & PARAMETER DIFF TABLE
# ==============================================================================
s = prs.slides.add_slide(blank)
add_header_footer(s, "1. สรุปการเปลี่ยนแปลงก่อน–หลังจูน และค่า Hyperparameter ที่ค้นพบ", "ภาพรวม",
                  "cv_results_v3_tuned/val_best_params.csv | test_final_comparison.csv")

kpis = [
    ("Combined LogReg (test)", "89.31% → 94.34%", "พุ่งขึ้น +5.03% หลังจูน C=20\nและ Refit train+val (FP=6, FN=9)", GREEN, SOFT_G),
    ("Best Test F1 (TF-IDF)", "95.56%", "Logistic Regression (C=20)\nAUC 0.9884 | Brier 0.0407 (-45%)", BLUE, SOFT_B),
    ("Combined อันดับ 1 (test)", "94.74%", "Linear SVM (C=5.0, sq.hinge)\nพุ่ง +2.72% จาก 92.02% (FP=6, FN=8)", TEAL, SOFT_T),
    ("Scam หลุดต่ำสุด (test)", "FN = 2 / 134", "Random Forest TF-IDF (log2)\nRecall 98.51% | F1 95.31%", AMBER, SOFT_A),
]
for i, (lk, bv, sv, col, bg) in enumerate(kpis):
    kx = 0.55 + i * 3.12
    rect(s, kx, 1.00, 2.90, 1.62, bg, border_color=col, border_pt=1.2)
    rect(s, kx, 1.00, 2.90, 0.08, col)
    tb(s, kx + 0.14, 1.14, 2.62, 0.30, lk, 11.2, True, SLATE, space_after=0)
    tb(s, kx + 0.14, 1.46, 2.66, 0.44, bv, 18.0, True, col, space_after=0)
    tb(s, kx + 0.14, 1.96, 2.62, 0.58, sv, 10.2, False, NAVY, space_after=1)

# Parameter Comparison Table (Before vs After on TF-IDF & Combined)
rect(s, 0.55, 2.82, 12.23, 4.06, LIGHT, border_color=BORDER, border_pt=1.0)
rect(s, 0.55, 2.82, 12.23, 0.46, NAVY)
tb(s, 0.72, 2.84, 11.9, 0.42, "เทียบค่าพารามิเตอร์เดิม (Default ใน run_sati_cv.py) กับค่าที่จูนได้จาก val (540 trials)", 13.5, True, "#FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=0)

tbl_shape = s.shapes.add_table(6, 5, Inches(0.68), Inches(3.38), Inches(11.97), Inches(3.38))
tbl = tbl_shape.table
for idx, cw in enumerate([1.95, 2.55, 2.50, 2.55, 2.42]):
    tbl.columns[idx].width = Inches(cw)

hdrs = ["โมเดล", "ค่าเดิม (Default)", "ค่าหลังจูน (TF-IDF)", "ค่าหลังจูน (Combined)", "ผลต่อ test (Combined)"]
rows = [
    ["Logistic Regression", "C = 2.0", "C = 20.0", "C = 20.0", "89.31% → 94.34% (+5.03%)"],
    ["Linear SVM", "C = 0.5, squared_hinge", "C = 0.3, hinge", "C = 5.0, squared_hinge", "92.02% → 94.74% (+2.72%)"],
    ["Random Forest", "n=200, max_feat='sqrt'", "n=200, max_feat='log2'", "n=200, max_feat='log2'", "91.67% → 94.38% (+2.71%)"],
    ["Multinomial NB", "alpha = 0.3", "alpha = 0.01", "alpha = 0.01", "93.09% → 91.51% (-1.58%)"],
    ["XGBoost", "n=300, depth=6, lr=0.1", "n=150, depth=5, lr=0.1", "n=150, depth=5, lr=0.2, sub=0.8", "91.11% → 90.77% (-0.34%)"],
]
for c, h_txt in enumerate(hdrs):
    cell = tbl.cell(0, c)
    cell.fill.solid(); cell.fill.fore_color.rgb = rgb(TEAL if c == 4 else SLATE)
    p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = h_txt; r.font.size = Pt(10.8); r.font.bold = True; r.font.color.rgb = rgb("#FFFFFF"); r.font.name = FONT
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE

for r_idx, row in enumerate(rows, start=1):
    is_pos = "+" in row[4]
    for c_idx, val in enumerate(row):
        cell = tbl.cell(r_idx, c_idx)
        cell.fill.solid()
        if c_idx == 4:
            cell.fill.fore_color.rgb = rgb(SOFT_G if is_pos else SOFT_R)
        else:
            cell.fill.fore_color.rgb = rgb("#FFFFFF" if r_idx % 2 == 1 else LIGHT)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run(); r.text = val
        r.font.size = Pt(10.2); r.font.bold = (c_idx in (0, 4))
        r.font.color.rgb = rgb((GREEN if is_pos else RED) if c_idx == 4 else NAVY)
        r.font.name = FONT
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE


# ==============================================================================
# SLIDES 3–5: DATA-DRIVEN CHARTS
# ==============================================================================
visual_slide(
    "2. ผลบนชุด val (N=200): ก่อนจูน vs หลังจูน ครบ 5 โมเดล × 3 ชุดฟีเจอร์",
    "01_val_before_after.png",
    [
        "บนชุด val (100 Normal / 100 Scam) ทั้ง 15 คู่ (5 โมเดล × 3 ชุดฟีเจอร์) ปรับตัวดีขึ้นทั้งหมด (+0.4% ถึง +4.5%) โดย Random Forest (max_features='log2') ขึ้นอันดับ 1 ทั้ง TF-IDF (93.20%) และ Combined (93.07%)",
        "ชุด Combined และ HF 25 ได้แรงส่งชัดเจนที่สุดจากการจูน: Combined LogReg +3.32% (88.0%→91.3%), Combined XGBoost +2.40% และ HF XGBoost +4.52% (81.6%→86.2%)",
    ],
    "cv_results_v3_tuned/val_best_params.csv | val_tuning_all_trials.csv (540 trials)",
    "ผลบน val",
)

visual_slide(
    "3. ผลสอบจริงบน test (N=268): Default vs Tuned vs Refit (train+val)",
    "02_test_before_after_f1.png",
    [
        "ชุด Combined เห็นผลชัดเจนที่สุดบน test ที่ไม่เคยแตะ: แค่เปลี่ยนพารามิเตอร์ (train เดิม) SVM +1.6%, RF +1.9%, LogReg +2.4% และเมื่อ Refit train+val พุ่งขึ้นเป็น 94.34%–94.74% (+2.7% ถึง +5.0%!)",
        "ชุด TF-IDF หลัง Refit ทำสถิติสูงสุดใหม่: Logistic Regression F1 = 95.56% (+2.18%) และ Random Forest F1 = 95.31% (+2.13%) ส่วน XGBoost/MNB บน val เกิด mild overfitting เล็กน้อยจึงไม่ขยับขึ้นบน test",
    ],
    "cv_results_v3_tuned/test_final_comparison.csv (Untouched test set: 134 Normal / 134 Scam)",
    "ผลสอบ test",
)

visual_slide(
    "4. เจาะลึกจำนวนทายผิด (FP/FN), Brier Score และ ROC-AUC ก่อน–หลังจูน",
    "03_test_fp_fn_auc_brier.png",
    [
        "ซ้าย: จำนวนข้อความทายผิดรวม (จาก 268 แถว) ลดลงฮวบ — Combined LogReg ลดจาก 28→15 แถว (-46%), Combined SVM ลดจาก 21→14 แถว (-33%), TF-IDF LogReg เหลือแค่ 12 แถว และ TF-IDF RF หลุด Scam แค่ 2 แถว!",
        "ขวา: ค่า Brier Score ดีขึ้นชัดเจนทุกตัวหลัก โดยเฉพาะ TF-IDF LogReg ลดจาก 0.0735→0.0407 (-45%) และ Combined LogReg ลดจาก 0.0789→0.0482 พร้อม ROC-AUC สูงถึง 0.985–0.988",
    ],
    "cv_results_v3_tuned/test_final_comparison.csv | val_vs_test_risk_bands.csv",
    "Error & Brier",
)


# ==============================================================================
# SLIDE 6: TAKEAWAYS — WHAT IMPROVED, WHAT OVERFIT, AND RECOMMENDATION
# ==============================================================================
s = prs.slides.add_slide(blank)
add_header_footer(s, "5. สรุปบทเรียนก่อน–หลังจูน: ตัวไหนได้ผลจริง vs ตัวไหน Overfit val", "ข้อสรุป",
                  "SATI_v3_val_tuning_report.md | run_sati_tune_val.py")

# Left card: What genuinely improved & why
rect(s, 0.55, 1.04, 6.00, 3.65, SOFT_G, border_color=GREEN, border_pt=1.2)
rect(s, 0.55, 1.04, 6.00, 0.46, GREEN)
tb(s, 0.72, 1.06, 5.68, 0.42, "สิ่งที่จูนแล้วดีขึ้นจริงบน test (และเหตุผลทางเทคนิค)", 13.5, True, "#FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=0)
tb(s, 0.72, 1.62, 5.68, 2.95, [
    "1. Combined (TF-IDF + 25 HF) ปลดล็อกเต็มที่ (+2.7% ถึง +5.0%): ค่าเดิม C=0.5/2.0 กดน้ำหนักแรงเกินไปสำหรับเวกเตอร์ผสม พอเพิ่ม C=5 (SVM) และ C=20 (LogReg) โมเดลใช้ทั้งคำ + 25 HF ได้ดีมาก (F1 94.3–94.7%)",
    "2. Random Forest ใช้ max_features='log2' แทน 'sqrt': บนเมทริกซ์ TF-IDF 3,000 คอลัมน์แบบ sparse การสุ่มฟีเจอร์แคบลง (log2) ช่วยให้ต้นไม้หลากหลายขึ้น → Recall พุ่งเป็น 98.5% (Scam หลุดแค่ 2/134)",
    "3. Refit ด้วย train+val (+200 ข้อความจริง) หลังล็อกพารามิเตอร์ ช่วยดัน AUC ขึ้นระดับ 0.985–0.988 และลด Brier ลงเกือบครึ่ง",
], 12.0, False, NAVY, space_after=6)

# Right card: Overfitting lesson & honest caveats
rect(s, 6.78, 1.04, 6.00, 3.65, SOFT_A, border_color=AMBER, border_pt=1.2)
rect(s, 6.78, 1.04, 6.00, 0.46, AMBER)
tb(s, 6.95, 1.06, 5.68, 0.42, "บทเรียนเรื่อง Overfit val ที่ใช้อธิบายกรรมการได้ดีมาก", 13.5, True, "#FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=0)
tb(s, 6.95, 1.62, 5.68, 2.95, [
    "• XGBoost (72 trials) และ MNB (alpha=0.01): คะแนนบน val ขึ้น +1.3% ถึง +2.4% แต่บน test กลับลดลงเล็กน้อย (-0.3% ถึง -1.6%) เพราะลองกริดใหญ่บน val ที่มี 200 แถว (1 แถว = 0.5%) ทำให้จำลักษณะเฉพาะของ val",
    "• Linear SVM (TF-IDF): ค่าเดิม C=0.5, squared_hinge ดีอยู่แล้ว (test 94.81%) การเปลี่ยนเป็น hinge ที่ชนะ val ทำให้ test ลดลงเล็กน้อย (94.20%)",
    "• นี่คือข้อพิสูจน์ว่าทำไม 'ต้องแยก val กับ test ออกจากกัน' ถ้าใช้ test จูนตรง ๆ เราจะไม่รู้เลยว่า XGBoost/MNB กำลัง overfit!",
], 12.0, False, NAVY, space_after=6)

# Bottom strip: Recommended production candidates
recs = [
    ("ตัวเลือก #1: แม่นรวม + ค่า % ดีที่สุด", "TF-IDF + Logistic Regression (C=20, Refit)\nTest F1 = 95.56% | AUC = 0.9884 | Brier = 0.0407 | FP=7, FN=5", BLUE, SOFT_B),
    ("ตัวเลือก #2: กัน Scam หลุดสูงสุด", "TF-IDF + Random Forest (log2, Calibrated)\nTest F1 = 95.31% | Recall = 98.51% (FN=2) | โซนเขียว Scam 1.0%", GREEN, SOFT_G),
    ("ตัวเลือก #3: ตรงคอมเมนต์ อ.จิ๊ก (Context+Content)", "Combined + Linear SVM (C=5) หรือ RF (log2)\nTest F1 = 94.74% / 94.38% | ใช้ 25 HF อธิบายเหตุผลความเสี่ยงได้", TEAL, SOFT_T),
]
for i, (rt, rb, col, bg) in enumerate(recs):
    rx = 0.55 + i * 4.14
    rect(s, rx, 4.92, 3.94, 1.96, bg, border_color=col, border_pt=1.2)
    rect(s, rx, 4.92, 0.10, 1.96, col)
    tb(s, rx + 0.22, 5.02, 3.60, 0.42, rt, 12.2, True, col, space_after=0)
    tb(s, rx + 0.22, 5.48, 3.60, 1.32, rb, 11.2, False, NAVY, space_after=3)

out_pptx = HERE / "SATI_v3_before_after_tuning.pptx"
prs.save(out_pptx)
print("Saved presentation:", out_pptx)
