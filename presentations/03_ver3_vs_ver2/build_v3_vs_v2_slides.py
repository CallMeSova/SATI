#!/usr/bin/env python3
"""SATI: สร้างสไลด์เปรียบเทียบชุดข้อมูล ver.3 (50/50) vs ver.2 (10 หน้า)
โฟลเดอร์แยก: d:/SATI/ver3_vs_ver2_slides/ (ไม่ทับ weekly_presentation และ 5fold_deep_dive_slides)
อ่านตัวเลขจริงทั้งหมดโดยตรงจาก dataset/ver2/, dataset/ver3/, cv_results_full/, cv_results_extra/,
cv_results_v3/, cv_results_v3_extra/
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CH = HERE / "charts"
CH.mkdir(exist_ok=True, parents=True)

# Data paths
DF_V2 = pd.read_csv(ROOT / "dataset/ver2/sati_dataset_ml_ready_v2.csv")
DF_V3 = pd.read_csv(ROOT / "dataset/ver3/sati_dataset_ml_ready_v3.csv")

CV2 = ROOT / "results/ver2/cv_5fold"
EX2 = ROOT / "results/ver2/cv_3seeds_extra"
CV3 = ROOT / "results/ver3/cv_5fold"
EX3 = ROOT / "results/ver3/cv_3seeds_extra"

sum_cv2 = pd.read_csv(CV2 / "cv_summary.csv")
sum_cv3 = pd.read_csv(CV3 / "cv_summary.csv")
sum_ex2 = pd.read_csv(EX2 / "summary_real_only.csv")
sum_ex3 = pd.read_csv(EX3 / "summary_real_only.csv")
fold_v2 = pd.read_csv(CV2 / "fold_composition.csv")
fold_v3 = pd.read_csv(CV3 / "fold_composition.csv")
ho_v2 = pd.read_csv(CV2 / "holdout_test_results.csv")
ho_v3 = pd.read_csv(CV3 / "holdout_test_results.csv")
cm_v2 = pd.read_csv(CV2 / "confusion_matrix_best_real_only.csv", index_col=0)
cm_v3 = pd.read_csv(CV3 / "confusion_matrix_best_real_only.csv", index_col=0)
src_v2 = pd.read_csv(EX2 / "per_source.csv")
src_v3 = pd.read_csv(EX3 / "per_source.csv")
risk_v2 = pd.read_csv(EX2 / "risk_levels.csv")
risk_v3 = pd.read_csv(EX3 / "risk_levels.csv")
cal_v2 = pd.read_csv(EX2 / "calibration_bins.csv")
cal_v3 = pd.read_csv(EX3 / "calibration_bins.csv")

# Palette (consistent with SATI visual identity)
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

V2_COL = "#64748B"   # Cool slate for ver.2 (baseline)
V3_COL = "#0D9488"   # Vibrant teal for ver.3 (new balanced)
NORM_C = "#2563EB"   # Blue for Normal
SCAM_C = "#DC2626"   # Red for Scam

plt.rcParams.update({
    "font.family": "Tahoma",
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11.5,
    "axes.edgecolor": BORDER,
})
W, H = 12.8, 5.2


def save(fig, name):
    fig.savefig(CH / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, title, body_lines, color=BLUE, fill=LIGHT, sub=None,
        title_sz=10.5, body_sz=8.8, hdr_h=0.58):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fill, ec=color, lw=1.4))
    ax.add_patch(FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.02", fc=color, ec="none"))
    if sub:
        ax.text(x + 0.14, y + h - hdr_h * 0.34, title, fontsize=title_sz, fontweight="bold", color="white", va="center")
        ax.text(x + 0.14, y + h - hdr_h * 0.76, sub, fontsize=7.8, color="#E2E8F0", va="center")
    else:
        ax.text(x + 0.14, y + h - hdr_h * 0.50, title, fontsize=title_sz, fontweight="bold", color="white", va="center")
    if body_lines:
        usable = h - hdr_h - 0.18
        step = min(0.32, usable / max(len(body_lines), 1))
        start = y + h - hdr_h - 0.22
        for i, ln in enumerate(body_lines):
            ax.text(x + 0.14, start - i * step, ln, fontsize=body_sz, color=NAVY, va="center")


def arrow(ax, x1, y1, x2, y2, color=NAVY, lw=2.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))


# ==============================================================================
# CHART 1: Dataset Structure Comparison — ver.2 vs ver.3 (50/50 across every slice)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.22, 1.0]})

slices = [
    ("ทั้งหมด\n(Total)", DF_V2, DF_V3),
    ("ข้อมูลจริง\n(Real-only)", DF_V2[DF_V2.source_type != "augmented_no_source"], DF_V3[DF_V3.source_type != "augmented_no_source"]),
    ("สังเคราะห์\n(Aug)", DF_V2[DF_V2.source_type == "augmented_no_source"], DF_V3[DF_V3.source_type == "augmented_no_source"]),
    ("Train", DF_V2[DF_V2.split == "train"], DF_V3[DF_V3.split == "train"]),
    ("Val\n(Real)", DF_V2[DF_V2.split == "val"], DF_V3[DF_V3.split == "val"]),
    ("Test\n(Real)", DF_V2[DF_V2.split == "test"], DF_V3[DF_V3.split == "test"]),
]

x = np.arange(len(slices))
w = 0.34
v2_scam_pct = [100 * d2.label.mean() for _, d2, _ in slices]
v3_scam_pct = [100 * d3.label.mean() for _, _, d3 in slices]
v2_n_lbl = [f"{int((d2.label==0).sum())}/{int((d2.label==1).sum())}" for _, d2, _ in slices]
v3_n_lbl = [f"{int((d3.label==0).sum())}/{int((d3.label==1).sum())}" for _, _, d3 in slices]

b1 = ax1.bar(x - w/2, v2_scam_pct, w, color=V2_COL, label="ver.2 (สัดส่วน Scam %)")
b2 = ax1.bar(x + w/2, v3_scam_pct, w, color=V3_COL, label="ver.3 (สัดส่วน Scam % = 50.0% เป๊ะ)")
ax1.axhline(50.0, color=AMBER, ls="--", lw=1.6, label="เป้าหมายสมดุล 50.0%")
ax1.set_xticks(x)
ax1.set_xticklabels([s[0] for s in slices], fontsize=10)
ax1.set_ylim(0, 70)
ax1.set_ylabel("สัดส่วนคลาส Scam (%)", fontweight="bold", color=NAVY)
ax1.set_title("สัดส่วน Scam (%) ในทุกชุดย่อย (ในแท่ง = Normal/Scam)", fontweight="bold", color=NAVY, pad=12)
ax1.grid(axis="y", alpha=0.25)
ax1.legend(loc="upper right", frameon=True, fontsize=9.2)

for rect_b, pct, nl in zip(b1, v2_scam_pct, v2_n_lbl):
    ax1.text(rect_b.get_x() + rect_b.get_width()/2, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom",
             fontsize=8.5, fontweight="bold", color=SLATE)
    ax1.text(rect_b.get_x() + rect_b.get_width()/2, 24.0, nl, ha="center", va="center",
             rotation=90, fontsize=8.0, color="white", fontweight="bold")
for rect_b, pct, nl in zip(b2, v3_scam_pct, v3_n_lbl):
    ax1.text(rect_b.get_x() + rect_b.get_width()/2, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom",
             fontsize=8.5, fontweight="bold", color=TEAL)
    ax1.text(rect_b.get_x() + rect_b.get_width()/2, 24.0, nl, ha="center", va="center",
             rotation=90, fontsize=8.0, color="white", fontweight="bold")

# Right panel: By source_type (Normal vs Scam in ver.2 vs ver.3)
sources = ["real_ocr", "public_github", "research_curated", "augmented_no_source"]
src_labels = ["real_ocr\n(ภาพถ่ายจริง)", "public_github\n(โอเพนซอร์ส)", "research_curated\n(งานวิจัย)", "augmented\n(สังเคราะห์ Train)"]
y_pos = np.arange(len(sources))
h = 0.19

v2_n = [int(((DF_V2.source_type == s) & (DF_V2.label == 0)).sum()) for s in sources]
v2_s = [int(((DF_V2.source_type == s) & (DF_V2.label == 1)).sum()) for s in sources]
v3_n = [int(((DF_V3.source_type == s) & (DF_V3.label == 0)).sum()) for s in sources]
v3_s = [int(((DF_V3.source_type == s) & (DF_V3.label == 1)).sum()) for s in sources]

ax2.barh(y_pos + 1.5*h, v2_n, h, color="#93C5FD", label="ver.2 Normal")
ax2.barh(y_pos + 0.5*h, v2_s, h, color="#FCA5A5", label="ver.2 Scam")
ax2.barh(y_pos - 0.5*h, v3_n, h, color=NORM_C, label="ver.3 Normal")
ax2.barh(y_pos - 1.5*h, v3_s, h, color=SCAM_C, label="ver.3 Scam")

for i in range(len(sources)):
    ax2.text(v2_n[i] + 5, y_pos[i] + 1.5*h, str(v2_n[i]), va="center", fontsize=8.2, color=SLATE)
    ax2.text(v2_s[i] + 5, y_pos[i] + 0.5*h, str(v2_s[i]), va="center", fontsize=8.2, color=SLATE)
    ax2.text(v3_n[i] + 5, y_pos[i] - 0.5*h, str(v3_n[i]), va="center", fontsize=8.4, fontweight="bold", color=NORM_C)
    ax2.text(v3_s[i] + 5, y_pos[i] - 1.5*h, str(v3_s[i]), va="center", fontsize=8.4, fontweight="bold", color=SCAM_C)

ax2.set_yticks(y_pos)
ax2.set_yticklabels(src_labels, fontsize=9.5)
ax2.set_xlim(0, 520)
ax2.set_xlabel("จำนวนข้อความ (แถว)", fontweight="bold", color=NAVY)
ax2.set_title("จำนวนแถวแยกรายแหล่งที่มา: ver.2 vs ver.3", fontweight="bold", color=NAVY, pad=12)
ax2.grid(axis="x", alpha=0.25)
ax2.legend(loc="lower right", frameon=True, fontsize=8.6, ncol=2)

fig.tight_layout(w_pad=2.2)
save(fig, "01_dataset_balance_v2_v3.png")


# ==============================================================================
# CHART 2: ver.3 Exact 50/50 Zero-Leakage Balancing Pipeline Flowchart
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H))
ax.axis("off")
ax.set_xlim(0, 13.0)
ax.set_ylim(0, 5.8)

box(ax, 0.15, 3.30, 2.85, 2.25, "1. กฎคลีนฐาน v2.0", [
    "• อ่าน Dataset Scamer SMS.xlsx",
    "• ตัดขยะ/ไม่ใช่ไทย + Relabel 40 แถว",
    "• ตัด <#> + ปิด PII + สกัด 25 HF",
    "• จัดกลุ่ม group_id (Jaccard ≥ 0.72)",
    "• 0 cross-class conflicts",
], color=NAVY, fill=LIGHT, sub="clean_and_verify_dataset.py", title_sz=10.0, body_sz=8.4)

box(ax, 3.40, 3.30, 3.00, 2.25, "2. สมดุลข้อมูลจริง 50/50", [
    "• เก็บ Normal จริงครบ 100% (670)",
    "• เก็บ real_ocr Scam ครบ 100% (108)",
    "• ลด Scam เกิน 113 แถวแบบยก group_id",
    "  จาก public_github & research_curated",
    "• ผลลัพธ์: จริง 670 / 670 (50.0%)",
], color=TEAL, fill=SOFT_T, sub="select_groups_to_drop_exact()", title_sz=10.0, body_sz=8.4)

box(ax, 6.80, 3.30, 2.90, 2.25, "3. แบ่ง Split 50/50 กันรั่ว", [
    "• Stratified Group Split ทีละคลาส",
    "• train (real): 436 / 436 (65%)",
    "• val  (real): 100 / 100 (15%)",
    "• test (real): 134 / 134 (20%)",
    "• group_id ซ้อนทับข้าม split = 0",
], color=BLUE, fill=SOFT_B, sub="split_real_groups_exact()", title_sz=10.0, body_sz=8.4)

box(ax, 10.10, 3.30, 2.75, 2.25, "4. สมดุล Aug เฉพาะ Train", [
    "• ตัด Aug ที่กลุ่มอยู่ val/test (478)",
    "• จำกัด ≤ 5 แถว/กลุ่ม (ตัด 2,454)",
    "• เก็บ Aug Normal ครบ (353 แถว)",
    "• ลด Aug Scam ยกกลุ่ม → 353 แถว",
    "• ผลลัพธ์: Aug 353 / 353 (50.0%)",
], color=INDIGO, fill=LIGHT, sub="MAX_AUG_PER_GROUP = 5", title_sz=10.0, body_sz=8.4)

arrow(ax, 3.04, 4.42, 3.36, 4.42)
arrow(ax, 6.44, 4.42, 6.76, 4.42)
arrow(ax, 9.74, 4.42, 10.06, 4.42)

# Bottom result summary banner (3 connected cards)
ax.plot([11.48, 11.48, 6.50], [3.26, 2.95, 2.95], color=GREEN, lw=2.0)
arrow(ax, 6.50, 2.96, 6.50, 2.65, color=GREEN, lw=2.2)

box(ax, 0.15, 0.25, 4.05, 2.35, "ผลลัพธ์ไฟล์ dataset/ver3/", [
    "• sati_dataset_ml_ready_v3.csv (2,046 × 33)",
    "• sati_dataset_cleaned_v3.csv (2,046 × 40)",
    "• cleaning_changelog_v3.csv (บันทึกทุกแถวที่ตัด)",
    "• review_queue_v3.csv (คิวตรวจผู้ติดป้ายคนที่ 2)",
    "• รวม 1,272 unique group_ids",
], color=GREEN, fill=SOFT_G, sub="build_dataset_v3.py (seed=42)", title_sz=10.2, body_sz=8.6)

box(ax, 4.48, 0.25, 4.05, 2.35, "ผลตรวจ Assertions ผ่าน 100%", [
    "• 50/50 เป๊ะ: Total (1023/1023), Real (670/670)",
    "• 50/50 เป๊ะ: Aug (353/353), Train/Val/Test",
    "• Group & Skeleton overlap ข้าม split = 0",
    "• Augmented ใน val/test = 0 แถว",
    "• PII/เบอร์โทร/<#>/ตัวเลขหลุด = 0 | HF = 25/25",
], color=TEAL, fill=SOFT_T, sub="Automated Audit Suite", title_sz=10.2, body_sz=8.6)

box(ax, 8.80, 0.25, 4.05, 2.35, "ทำไมไม่ Oversample Normal แทน?", [
    "• การก๊อปปี้หรือสังเคราะห์ Normal เพิ่มจะทำให้",
    "  ข้อความซ้ำ/เทมเพลตเดิมมากเกินจริง",
    "• Group-Aware Downsampling ของ Scam",
    "  รักษาความหลากหลายตาม category และ source",
    "• ไม่เสียข้อมูล Normal จริงแม้แต่แถวเดียว",
], color=AMBER, fill=SOFT_A, sub="เหตุผลเชิงระเบียบวิธีวิจัย", title_sz=10.2, body_sz=8.6)

save(fig, "02_v3_balancing_pipeline.png")


# ==============================================================================
# CHART 3: 5-Fold Composition Balance — ver.2 vs ver.3
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.15, 1.0]})

folds = fold_v2["fold"].values
x = np.arange(len(folds))
w = 0.34

b1 = ax1.bar(x - w/2, fold_v2["test_scam_pct"], w, color=V2_COL, label="ver.2 (55.4% – 55.6%)")
b2 = ax1.bar(x + w/2, fold_v3["test_scam_pct"], w, color=V3_COL, label="ver.3 (49.9% – 50.1%)")
ax1.axhline(50.0, color=AMBER, ls="--", lw=1.8, label="เส้นสมดุล 50.0%")
for r in b1:
    ax1.text(r.get_x() + r.get_width()/2, r.get_height() + 0.5, f"{r.get_height():.1f}%",
             ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=SLATE)
for r in b2:
    ax1.text(r.get_x() + r.get_width()/2, r.get_height() + 0.5, f"{r.get_height():.1f}%",
             ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=TEAL)

ax1.set_xticks(x)
ax1.set_xticklabels([f"Fold {f}" for f in folds], fontsize=10.5)
ax1.set_ylim(40, 62)
ax1.set_ylabel("สัดส่วน Scam ใน Test Fold (%)", fontweight="bold", color=NAVY)
ax1.set_title("สัดส่วน Scam (%) ราย Fold ใน StratifiedGroupKFold", fontweight="bold", color=NAVY, pad=12)
ax1.grid(axis="y", alpha=0.25)
ax1.legend(loc="upper right", frameon=True, fontsize=9.2)

# Right panel: Fold real_n & groups count comparison
b3 = ax2.bar(x - w/2, fold_v2["test_real_n"], w, color="#94A3B8", label="ver.2 Test Real N (~291/fold)")
b4 = ax2.bar(x + w/2, fold_v3["test_real_n"], w, color=BLUE, label="ver.3 Test Real N (~268/fold)")
for r, g in zip(b3, fold_v2["test_groups"]):
    ax2.text(r.get_x() + r.get_width()/2, r.get_height() + 4, f"{int(r.get_height())}\n({int(g)}g)",
             ha="center", va="bottom", fontsize=8.3, color=SLATE)
for r, g in zip(b4, fold_v3["test_groups"]):
    ax2.text(r.get_x() + r.get_width()/2, r.get_height() + 4, f"{int(r.get_height())}\n({int(g)}g)",
             ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=BLUE)

ax2.set_xticks(x)
ax2.set_xticklabels([f"Fold {f}" for f in folds], fontsize=10.5)
ax2.set_ylim(0, 355)
ax2.set_ylabel("จำนวนข้อความจริงใน Test Fold (แถว)", fontweight="bold", color=NAVY)
ax2.set_title("จำนวนแถวจริง & จำนวนกลุ่ม (g) ต่อ Fold — 0 กลุ่มซ้อน", fontweight="bold", color=NAVY, pad=12)
ax2.grid(axis="y", alpha=0.25)
ax2.legend(loc="lower right", frameon=True, fontsize=9.0)

fig.tight_layout(w_pad=2.2)
save(fig, "03_fold_balance_v2_v3.png")


# ==============================================================================
# CHART 4: 5-Fold CV Main Results (run_sati_cv.py, real_only) — ver.2 vs ver.3
# ==============================================================================
models_order = ["Linear SVM", "Logistic Regression", "Random Forest", "XGBoost", "Multinomial NB"]
short_names = ["Linear\nSVM", "Logistic\nReg.", "Random\nForest", "XGBoost", "Multinomial\nNB"]
feat_specs = [
    ("tfidf", "TF-IDF อย่างเดียว (Context)"),
    ("combined", "TF-IDF + 25 HF (Combined)"),
    ("hf", "Handcrafted 25 ตัว (Content)"),
]

fig, axes = plt.subplots(1, 3, figsize=(W, H), sharey=True)
r2 = sum_cv2[sum_cv2.scope == "real_only"]
r3 = sum_cv3[sum_cv3.scope == "real_only"]

for ax, (fcode, ftitle) in zip(axes, feat_specs):
    sub2 = r2[r2.feat_set == fcode].set_index("model").loc[models_order]
    sub3 = r3[r3.feat_set == fcode].set_index("model").loc[models_order]
    x = np.arange(len(models_order))
    w = 0.36
    y2 = sub2["f1_mean"].values * 100
    s2 = sub2["f1_std"].values * 100
    y3 = sub3["f1_mean"].values * 100
    s3 = sub3["f1_std"].values * 100

    b1 = ax.bar(x - w/2, y2, w, yerr=s2, capsize=3, color=V2_COL, error_kw={"ecolor": NAVY, "lw": 1.0}, label="ver.2 (44.4/55.6)")
    b2 = ax.bar(x + w/2, y3, w, yerr=s3, capsize=3, color=V3_COL, error_kw={"ecolor": NAVY, "lw": 1.0}, label="ver.3 (50.0/50.0)")

    for rect_b, val, sd in zip(b1, y2, s2):
        ax.text(rect_b.get_x() + rect_b.get_width()/2, val + sd + 0.6, f"{val:.1f}",
                ha="center", va="bottom", fontsize=7.8, color=SLATE)
    for rect_b, val, sd in zip(b2, y3, s3):
        ax.text(rect_b.get_x() + rect_b.get_width()/2, val + sd + 0.6, f"{val:.1f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylim(75, 101)
    ax.set_title(ftitle, fontweight="bold", color=NAVY, pad=10, fontsize=11)
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("F1-Score บนข้อมูลจริง (real_only, %)", fontweight="bold", color=NAVY)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.2)
save(fig, "04_cv_5fold_v2_vs_v3.png")


# ==============================================================================
# CHART 5: 3-Seed x 5-Fold Extra Analysis (F1 ± SD, ROC-AUC, Brier Score)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.22, 1.0]})

top_pairs = [
    ("context", "Linear SVM", "Context\nLinear SVM"),
    ("context", "Logistic Regression", "Context\nLogReg"),
    ("context", "Random Forest", "Context\nRF"),
    ("both", "XGBoost", "Combined\nXGBoost"),
    ("both", "Random Forest", "Combined\nRF"),
    ("both", "Linear SVM", "Combined\nLinear SVM"),
    ("content", "Random Forest", "Content\nRF"),
]

x = np.arange(len(top_pairs))
w = 0.36
f1_2, sd_2, f1_3, sd_3 = [], [], [], []
auc_2, auc_3, br_2, br_3 = [], [], [], []

for f, m, _ in top_pairs:
    row2 = sum_ex2[(sum_ex2.feat == f) & (sum_ex2.model == m)].iloc[0]
    row3 = sum_ex3[(sum_ex3.feat == f) & (sum_ex3.model == m)].iloc[0]
    f1_2.append(row2.f1_mean * 100); sd_2.append(row2.f1_std * 100)
    f1_3.append(row3.f1_mean * 100); sd_3.append(row3.f1_std * 100)
    auc_2.append(row2.auc_mean); auc_3.append(row3.auc_mean)
    br_2.append(row2.brier_mean); br_3.append(row3.brier_mean)

b1 = ax1.bar(x - w/2, f1_2, w, yerr=sd_2, capsize=3, color=V2_COL, error_kw={"ecolor": NAVY, "lw": 1.0}, label="ver.2 (3 seeds × 5 folds)")
b2 = ax1.bar(x + w/2, f1_3, w, yerr=sd_3, capsize=3, color=V3_COL, error_kw={"ecolor": NAVY, "lw": 1.0}, label="ver.3 (3 seeds × 5 folds)")

for i, (r1, r2_b) in enumerate(zip(b1, b2)):
    ax1.text(r1.get_x() + r1.get_width()/2, f1_2[i] + sd_2[i] + 0.4, f"{f1_2[i]:.2f}",
             ha="center", va="bottom", fontsize=7.6, color=SLATE)
    ax1.text(r2_b.get_x() + r2_b.get_width()/2, f1_3[i] + sd_3[i] + 0.4, f"{f1_3[i]:.2f}",
             ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEAL)

# Highlight winner Linear SVM Context
ax1.annotate("ดีขึ้น +0.14% & SD ลด 33%\n(±1.62% → ±1.08%)",
             xy=(0 + w/2, f1_3[0] + sd_3[0] + 1.5), xytext=(1.35, 98.4),
             fontsize=8.6, fontweight="bold", color=GREEN,
             arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4),
             bbox=dict(boxstyle="round,pad=0.25", fc=SOFT_G, ec=GREEN, lw=1.0))

ax1.set_xticks(x)
ax1.set_xticklabels([p[2] for p in top_pairs], fontsize=8.6)
ax1.set_ylim(85, 101)
ax1.set_ylabel("F1-Score (real_only, %)", fontweight="bold", color=NAVY)
ax1.set_title("เปรียบเทียบ F1 ± SD (15 รอบ/โมเดล): ver.2 vs ver.3", fontweight="bold", color=NAVY, pad=12)
ax1.grid(axis="y", alpha=0.25)
ax1.legend(loc="lower left", frameon=True, fontsize=8.8)

# Right panel: ROC-AUC & Brier (dual metric horizontal/grouped)
y = np.arange(len(top_pairs))
ax2.plot(auc_2, y, "o--", color=V2_COL, lw=1.8, ms=7, label="ver.2 ROC-AUC")
ax2.plot(auc_3, y, "s-", color=V3_COL, lw=2.2, ms=7.5, label="ver.3 ROC-AUC")
for i in range(len(top_pairs)):
    ax2.text(min(auc_2[i], auc_3[i]) - 0.0025, y[i], f"{auc_2[i]:.4f} → {auc_3[i]:.4f}",
             ha="right", va="center", fontsize=8.3, color=NAVY)
    # Show Brier badge on right edge
    b_col = GREEN if br_3[i] <= br_2[i] else SLATE
    ax2.text(0.9965, y[i], f"Brier: {br_3[i]:.4f}", ha="left", va="center", fontsize=8.2,
             fontweight="bold" if i == 0 else "normal", color=b_col)

ax2.set_yticks(y)
ax2.set_yticklabels([p[2].replace("\n", " ") for p in top_pairs], fontsize=8.8)
ax2.invert_yaxis()
ax2.set_xlim(0.928, 1.015)
ax2.set_xlabel("ROC-AUC (ยิ่งใกล้ 1.0 ยิ่งดี)  |  Brier (ยิ่งต่ำยิ่งดี)", fontweight="bold", color=NAVY)
ax2.set_title("ความสามารถแยกแยะ (ROC-AUC) & Brier Score", fontweight="bold", color=NAVY, pad=12)
ax2.grid(axis="x", alpha=0.25)
ax2.legend(loc="upper left", frameon=True, fontsize=8.8)

fig.tight_layout(w_pad=2.2)
save(fig, "05_extra_3seeds_v2_vs_v3.png")


# ==============================================================================
# CHART 6: Confusion Matrix (Best Combined OOF) & Hold-out Test Comparison
# ==============================================================================
fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.48], wspace=0.40, left=0.07, right=0.98, top=0.88, bottom=0.14)
ax_cm2 = fig.add_subplot(gs[0, 0])
ax_cm3 = fig.add_subplot(gs[0, 1])
ax_ho  = fig.add_subplot(gs[0, 2])

def draw_cm(ax, mat, title, subtitle, cmap="Blues"):
    arr = mat.values
    im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=max(arr.max(), 760))
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["ทาย Normal", "ทาย Scam"], fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(["จริง Normal", "จริง Scam"], fontsize=9.5, fontweight="bold")
    labels_cell = [["TN", "FP"], ["FN", "TP"]]
    row_sums = arr.sum(axis=1)
    for r in range(2):
        for c in range(2):
            val = arr[r, c]
            pct = 100.0 * val / row_sums[r]
            txt_col = "white" if val > 380 else NAVY
            ax.text(c, r, f"{labels_cell[r][c]} = {val}\n({pct:.1f}%)",
                    ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_col)
    ax.set_title(f"{title}\n{subtitle}", fontweight="bold", color=NAVY, fontsize=10.2, pad=10)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(BORDER)

draw_cm(ax_cm2, cm_v2, "ver.2 OOF Best Combined", "Linear SVM (N=1,453 | 670/783)", cmap="Greys")
draw_cm(ax_cm3, cm_v3, "ver.3 OOF Best Combined", "XGBoost (N=1,340 | 670/670)", cmap="BuGn")

# Right: Hold-out Test comparison (v2 N=291 vs v3 N=268)
ho_specs = [
    ("tfidf", "Linear SVM", "TF-IDF\nLinear SVM"),
    ("tfidf", "Logistic Regression", "TF-IDF\nLogReg"),
    ("tfidf", "Random Forest", "TF-IDF\nRF"),
    ("combined", "Linear SVM", "Comb.\nLinear SVM"),
    ("combined", "XGBoost", "Comb.\nXGBoost"),
]
x = np.arange(len(ho_specs))
w = 0.36
v2_ho_f1 = [ho_v2[(ho_v2.feat_set == f) & (ho_v2.model == m)].iloc[0].f1 * 100 for f, m, _ in ho_specs]
v3_ho_f1 = [ho_v3[(ho_v3.feat_set == f) & (ho_v3.model == m)].iloc[0].f1 * 100 for f, m, _ in ho_specs]
v2_ho_fn = [int(ho_v2[(ho_v2.feat_set == f) & (ho_v2.model == m)].iloc[0].FN) for f, m, _ in ho_specs]
v3_ho_fn = [int(ho_v3[(ho_v3.feat_set == f) & (ho_v3.model == m)].iloc[0].FN) for f, m, _ in ho_specs]

b1 = ax_ho.bar(x - w/2, v2_ho_f1, w, color=V2_COL, label="ver.2 Hold-out (N=291)")
b2 = ax_ho.bar(x + w/2, v3_ho_f1, w, color=V3_COL, label="ver.3 Hold-out (N=268, 50/50)")
for i in range(len(ho_specs)):
    ax_ho.text(x[i] - w/2 - 0.02, v2_ho_f1[i] + 0.30, f"{v2_ho_f1[i]:.1f}\nFN={v2_ho_fn[i]}",
               ha="center", va="bottom", fontsize=6.9, color=SLATE)
    ax_ho.text(x[i] + w/2 + 0.02, v3_ho_f1[i] + 0.30, f"{v3_ho_f1[i]:.1f}\nFN={v3_ho_fn[i]}",
               ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL)

ax_ho.set_xticks(x)
ax_ho.set_xticklabels([s[2] for s in ho_specs], fontsize=8.5)
ax_ho.set_ylim(85, 98.5)
ax_ho.set_ylabel("Hold-out Test F1-Score (%)", fontweight="bold", color=NAVY)
ax_ho.set_title("ผล Hold-out Test จริง: ver.2 vs ver.3", fontweight="bold", color=NAVY, fontsize=10.8, pad=10)
ax_ho.grid(axis="y", alpha=0.25)
ax_ho.legend(loc="lower right", frameon=True, fontsize=8.4)

save(fig, "06_cm_and_holdout_v2_vs_v3.png")


# ==============================================================================
# CHART 7: Per-Source Accuracy & 3-Level Risk Bands (Green / Yellow / Red)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.0, 1.18]})

srcs = ["public_github", "real_ocr", "research_curated"]
src_thai = ["public_github\n(โอเพนซอร์ส)", "real_ocr\n(ภาพถ่ายจริง)", "research_curated\n(งานวิจัย)"]
s2 = src_v2.set_index("source_type").loc[srcs]
s3 = src_v3.set_index("source_type").loc[srcs]
x = np.arange(len(srcs))
w = 0.34

b1 = ax1.bar(x - w/2, s2["acc"] * 100, w, color=V2_COL, label="ver.2 (XGBoost 3-seed)")
b2 = ax1.bar(x + w/2, s3["acc"] * 100, w, color=V3_COL, label="ver.3 (XGBoost 3-seed)")
for i in range(len(srcs)):
    a2, n2 = s2["acc"].iloc[i] * 100, int(s2["n"].iloc[i])
    a3, n3 = s3["acc"].iloc[i] * 100, int(s3["n"].iloc[i])
    ax1.text(x[i] - w/2, a2 + 0.3, f"{a2:.2f}%\n(n={n2})", ha="center", va="bottom", fontsize=8.4, color=SLATE)
    diff = a3 - a2
    sign = "+" if diff >= 0 else ""
    ax1.text(x[i] + w/2, a3 + 0.3, f"{a3:.2f}%\n({sign}{diff:.2f}%)", ha="center", va="bottom",
             fontsize=8.5, fontweight="bold", color=GREEN if diff >= 0 else TEAL)

ax1.set_xticks(x)
ax1.set_xticklabels(src_thai, fontsize=9.8)
ax1.set_ylim(86, 102)
ax1.set_ylabel("Accuracy รายแหล่งข้อมูล (%)", fontweight="bold", color=NAVY)
ax1.set_title("ความแม่นยำรายแหล่งที่มา (real_only): ver.2 vs ver.3", fontweight="bold", color=NAVY, pad=12)
ax1.grid(axis="y", alpha=0.25)
ax1.legend(loc="lower right", frameon=True, fontsize=8.8)

# Right: 3-Level Risk Bands (<0.2 / 0.2-0.8 / >=0.8) empirical scam rate
r2_row = risk_v2[(risk_v2.green_below == 0.2) & (risk_v2.red_from == 0.8)].iloc[0]
r3_row = risk_v3[(risk_v3.green_below == 0.2) & (risk_v3.red_from == 0.8)].iloc[0]

zones = ["โซนเขียว\n(P < 20%)", "โซนเหลือง\n(20% ≤ P < 80%)", "โซนแดง\n(P ≥ 80%)"]
z_v2 = [r2_row.green_scam_pct, r2_row.yellow_scam_pct, r2_row.red_scam_pct]
z_v3 = [r3_row.green_scam_pct, r3_row.yellow_scam_pct, r3_row.red_scam_pct]
n_v2 = [int(r2_row.green_n), int(r2_row.yellow_n), int(r2_row.red_n)]
n_v3 = [int(r3_row.green_n), int(r3_row.yellow_n), int(r3_row.red_n)]
z_cols = [GREEN, AMBER, RED]

x2 = np.arange(3)
b3 = ax2.bar(x2 - w/2, z_v2, w, color=[c + "77" for c in z_cols], edgecolor=z_cols, lw=1.4, label="ver.2 (แถบสีอ่อน)")
b4 = ax2.bar(x2 + w/2, z_v3, w, color=z_cols, edgecolor=NAVY, lw=1.0, label="ver.3 (แถบสีเข้ม)")

for i in range(3):
    ax2.text(x2[i] - w/2, z_v2[i] + 1.5, f"{z_v2[i]:.1f}%\n(n={n_v2[i]})", ha="center", va="bottom", fontsize=8.6, color=SLATE)
    ax2.text(x2[i] + w/2, z_v3[i] + 1.5, f"{z_v3[i]:.1f}%\n(n={n_v3[i]})", ha="center", va="bottom",
             fontsize=8.8, fontweight="bold", color=z_cols[i])

ax2.set_xticks(x2)
ax2.set_xticklabels(zones, fontsize=10.0, fontweight="bold")
ax2.set_ylim(0, 114)
ax2.set_ylabel("อัตรา Scam จริงในแต่ละโซน (%)", fontweight="bold", color=NAVY)
ax2.set_title("เกณฑ์ความเสี่ยง 3 สี (0.20 / 0.80): ver.2 vs ver.3", fontweight="bold", color=NAVY, pad=12)
ax2.grid(axis="y", alpha=0.25)
ax2.legend(loc="upper left", frameon=True, fontsize=8.8)

fig.tight_layout(w_pad=2.2)
save(fig, "07_source_and_risk_v2_vs_v3.png")

print("Generated all 7 charts in:", CH)


# ==============================================================================
# BUILD POWERPOINT DECK (10 SLIDES, 16:9 WIDESCREEN)
# ==============================================================================
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]
FONT = "Tahoma"
TOTAL_SLIDES = 10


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


def tb(slide, x, y, w, h, text, size=15, bold=False, color=NAVY,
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
    rect(s, 0, 0, 13.333, 0.12, TEAL)
    tb(s, 0.55, 0.24, 10.5, 0.62, title, 22.5, True, NAVY, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    if tag:
        rect(s, 11.15, 0.28, 1.63, 0.40, SOFT_T, border_color=TEAL, border_pt=1.0)
        tb(s, 11.15, 0.28, 1.63, 0.40, tag, 12, True, TEAL, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, space_after=0)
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
    rect(s, 0.55, 5.82, 0.10, 1.15, TEAL)
    tb(s, 0.78, 5.86, 11.88, 1.07, caption_lines, 13.8, False, NAVY, anchor=MSO_ANCHOR.MIDDLE, space_after=4)
    return s


# ==============================================================================
# SLIDE 1: COVER
# ==============================================================================
s = prs.slides.add_slide(blank)
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0, 0, 0.22, 7.5, TEAL)
rect(s, 0.85, 3.55, 2.8, 0.08, AMBER)

rect(s, 0.85, 1.00, 4.75, 0.42, TEAL)
tb(s, 0.85, 1.00, 4.75, 0.42, "SATI DATASET EXPERIMENT  •  VER.3 vs VER.2", 11.5, True, "#FFFFFF", PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE, space_after=0)

tb(s, 0.85, 1.65, 11.7, 1.75, "เปรียบเทียบชุดข้อมูล ver.3 (50/50)\nกับชุดข้อมูล ver.2", 40, True, "#FFFFFF", space_after=6)
tb(s, 0.85, 3.82, 11.6, 1.25, [
    "ผลการจัดสมดุลคลาส Normal : Scam ให้เท่ากันเป๊ะ 50/50 แบบไม่เกิด Data Leakage",
    "พร้อมผลทดสอบ Stratified Group 5-Fold CV (1 Seed และ 3 Seeds) บน PyThaiNLP + 5 โมเดลหลัก",
], 19, False, "#CBD5E1", space_after=6)

# 3 highlight pills on cover
pills = [
    ("ver.2 (เดิม)", "2,219 แถว  |  44.4% : 55.6%", SLATE),
    ("ver.3 (ใหม่ 50/50)", "2,046 แถว  |  50.0% : 50.0%", TEAL),
    ("Best 3-Seed F1 (ver.3)", "95.09% ± 1.08% (Linear SVM)", GREEN),
]
for i, (h_txt, b_txt, col) in enumerate(pills):
    px = 0.85 + i * 3.95
    rect(s, px, 5.30, 3.70, 0.96, "#0F172A", border_color=col, border_pt=1.5)
    rect(s, px, 5.30, 0.10, 0.96, col)
    tb(s, px + 0.22, 5.37, 3.38, 0.34, h_txt, 12.5, True, "#E2E8F0", space_after=0)
    tb(s, px + 0.22, 5.73, 3.38, 0.42, b_txt, 14.5, True, "#FFFFFF", space_after=0)

tb(s, 0.85, 6.62, 11.6, 0.45,
   "ไฟล์ชุดข้อมูล: dataset/ver1/, dataset/ver2/, dataset/ver3/  |  ผลรัน 5-Fold: cv_results_full/, cv_results_extra/, cv_results_v3/, cv_results_v3_extra/",
   11.5, False, "#94A3B8", space_after=0)


# ==============================================================================
# SLIDE 2: EXECUTIVE SUMMARY + VERSION FOLDER STRUCTURE
# ==============================================================================
s = prs.slides.add_slide(blank)
add_header_footer(s, "1. สรุปภาพรวม: โครงสร้างโฟลเดอร์เวอร์ชัน และไฮไลต์ ver.3 vs ver.2", "ภาพรวม",
                  "dataset/ver1..ver3 | build_dataset_v3.py | SATI_cv_results_v3.md")

# Top 4 KPI Cards
kpis = [
    ("สัดส่วน Normal : Scam", "50.0% : 50.0%", "เท่ากันเป๊ะทั้ง Total, Real, Aug,\nTrain, Val และ Test", TEAL, SOFT_T),
    ("ข้อมูลจริงที่คงไว้", "670 / 670", "ไม่เสีย Normal จริง (100%)\nและไม่เสีย real_ocr Scam (100%)", BLUE, SOFT_B),
    ("Best 3-Seed CV F1", "95.09% ± 1.08%", "Linear SVM (TF-IDF)\nสูงกว่า v2 (+0.14%) และ SD ลด 33%", GREEN, SOFT_G),
    ("สมดุล FP vs FN (OOF)", "43 vs 40", "XGBoost Combined (real_only)\nลดอคติจากคลาส Scam ที่มีมากกว่า", AMBER, SOFT_A),
]
for i, (label_k, big_v, sub_v, col, bg) in enumerate(kpis):
    kx = 0.55 + i * 3.12
    rect(s, kx, 1.02, 2.90, 1.62, bg, border_color=col, border_pt=1.2)
    rect(s, kx, 1.02, 2.90, 0.08, col)
    tb(s, kx + 0.14, 1.16, 2.62, 0.30, label_k, 11.5, True, SLATE, space_after=0)
    tb(s, kx + 0.14, 1.48, 2.66, 0.44, big_v, 18.5, True, col, space_after=0)
    tb(s, kx + 0.14, 1.98, 2.62, 0.58, sub_v, 10.5, False, NAVY, space_after=1)

# Left Table: ver1 vs ver2 vs ver3 comparison
rect(s, 0.55, 2.86, 7.65, 3.98, LIGHT, border_color=BORDER, border_pt=1.0)
rect(s, 0.55, 2.86, 7.65, 0.46, NAVY)
tb(s, 0.72, 2.88, 7.35, 0.42, "เปรียบเทียบวิวัฒนาการชุดข้อมูล SATI (ver.1 → ver.2 → ver.3)", 13.5, True, "#FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=0)

tbl_shape = s.shapes.add_table(6, 4, Inches(0.68), Inches(3.44), Inches(7.38), Inches(3.26))
tbl = tbl_shape.table
col_widths = [2.25, 1.55, 1.72, 1.86]
for idx, cw in enumerate(col_widths):
    tbl.columns[idx].width = Inches(cw)

headers = ["รายการเปรียบเทียบ", "ver.1 (ดิบ)", "ver.2 (คลีนกันรั่ว)", "ver.3 (สมดุล 50/50)"]
rows_data = [
    ["จำนวนแถวทั้งหมด", "5,192 แถว", "2,219 แถว", "2,046 แถว"],
    ["Normal : Scam", "2,408 : 2,784", "986 : 1,233", "1,023 : 1,023"],
    ["สัดส่วนคลาส (%)", "46.4% : 53.6%", "44.4% : 55.6%", "50.0% : 50.0%"],
    ["ข้อมูลจริง (Real-only)", "1,453 (46/54)", "1,453 (46.1/53.9)", "1,340 (50.0/50.0)"],
    ["Leakage / กลุ่มซ้อน", "19.1% (template)", "0 (1,407 groups)", "0 (1,272 groups)"],
]
for c, h_txt in enumerate(headers):
    cell = tbl.cell(0, c)
    cell.fill.solid(); cell.fill.fore_color.rgb = rgb(TEAL if c == 3 else SLATE)
    p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = h_txt; r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = rgb("#FFFFFF"); r.font.name = FONT
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE

for r_idx, row in enumerate(rows_data, start=1):
    for c_idx, val in enumerate(row):
        cell = tbl.cell(r_idx, c_idx)
        cell.fill.solid()
        if c_idx == 3:
            cell.fill.fore_color.rgb = rgb(SOFT_T)
        else:
            cell.fill.fore_color.rgb = rgb("#FFFFFF" if r_idx % 2 == 1 else LIGHT)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
        r = p.add_run(); r.text = val
        r.font.size = Pt(10.8); r.font.bold = (c_idx in (0, 3))
        r.font.color.rgb = rgb(TEAL if c_idx == 3 else NAVY)
        r.font.name = FONT
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE

# Right card: Folder layout
rect(s, 8.42, 2.86, 4.36, 3.98, LIGHT, border_color=TEAL, border_pt=1.2)
rect(s, 8.42, 2.86, 4.36, 0.46, TEAL)
tb(s, 8.58, 2.88, 4.05, 0.42, "โครงสร้างโฟลเดอร์ใหม่ใน d:\\SATI\\", 13.5, True, "#FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=0)
tb(s, 8.60, 3.44, 4.05, 3.30, [
    "dataset/",
    "  ├── ver1/",
    "  │     └── sati_dataset_v1.csv",
    "  ├── ver2/",
    "  │     ├── sati_dataset_ml_ready_v2.csv",
    "  │     ├── sati_dataset_cleaned.csv",
    "  │     ├── cleaning_changelog.csv",
    "  │     └── review_queue.csv",
    "  └── ver3/  (ใหม่ — สมดุล 50/50)",
    "        ├── sati_dataset_ml_ready_v3.csv",
    "        ├── sati_dataset_cleaned_v3.csv",
    "        ├── cleaning_changelog_v3.csv",
    "        └── review_queue_v3.csv",
    "cv_results_v3/  &  cv_results_v3_extra/",
], 10.6, False, NAVY, space_after=1)


# ==============================================================================
# SLIDES 3–9: DATA-DRIVEN VISUAL COMPARISON SLIDES
# ==============================================================================
visual_slide(
    "2. โครงสร้างข้อมูล ver.2 vs ver.3: สมดุล 50/50 ครบทุกมิติ",
    "01_dataset_balance_v2_v3.png",
    [
        "ซ้าย: ใน ver.2 สัดส่วนคลาส Scam เอียงไปทาง 53.9%–58.7% ในทุกชุดย่อย ส่วน ver.3 ปรับเป็น 50.0% เป๊ะครบทุกชุด (Total 1023/1023, Real 670/670, Aug 353/353, Train/Val/Test)",
        "ขวา: แยกตามแหล่งที่มา — คง Normal จริงครบ 100% (670 แถว) และคง real_ocr Scam ครบ 100% (108 แถว) โดยลดเฉพาะส่วนเกินของ Scam ใน public_github และ research_curated",
    ],
    "dataset/ver2/sati_dataset_ml_ready_v2.csv | dataset/ver3/sati_dataset_ml_ready_v3.csv",
    "ข้อมูล 50/50",
)

visual_slide(
    "3. กระบวนการสร้าง ver.3 แบบสมดุล 50/50 โดยไม่เกิด Data Leakage",
    "02_v3_balancing_pipeline.png",
    [
        "ใช้กฎคลีน, ปิด PII, สกัด 25 ฟีเจอร์ก่อน Masking และจัดกลุ่ม group_id เดียวกับ ver.2 แล้วทำ Group-Aware Stratified Downsampling ทีละกลุ่ม (ไม่ฉีกกลุ่มกลางคัน)",
        "เลือกวิธีลด Scam ยกกลุ่มแทนการ Oversample Normal เพื่อให้ทุกข้อความในชุดข้อมูลเป็นข้อความจริงที่หลากหลาย ไม่เพิ่มแถวซ้ำเทียม และผ่านการตรวจ Assertions ครบ 100%",
    ],
    "dataset/build_dataset_v3.py | dataset/clean_and_verify_dataset.py",
    "วิธีจัดสมดุล",
)

visual_slide(
    "4. ความสมดุลราย Fold ใน Stratified Group 5-Fold: ver.2 vs ver.3",
    "03_fold_balance_v2_v3.png",
    [
        "ซ้าย: สัดส่วน Scam ในแต่ละ Test Fold ของ ver.3 อยู่ที่ 49.9%–50.1% (เกาะเส้น 50% ทุก Fold) เทียบกับ ver.2 ที่อยู่ที่ 55.4%–55.6% ช่วยตัดอคติจากความถี่คลาส",
        "ขวา: ทุก Fold ใน ver.3 มีข้อความจริง 265–274 แถว (254–255 กลุ่ม) และผ่าน assert train ∩ test = 0 กลุ่มทุก Fold ไม่มีการรั่วของเทมเพลตข้าม Fold",
    ],
    "cv_results_full/fold_composition.csv | cv_results_v3/fold_composition.csv",
    "5-Fold Split",
)

visual_slide(
    "5. ผล 5-Fold CV หลัก (run_sati_cv.py, real_only): ver.2 vs ver.3",
    "04_cv_5fold_v2_vs_v3.png",
    [
        "TF-IDF อย่างเดียวยังคงทำคะแนนสูงสุดทั้งสองเวอร์ชัน: Linear SVM ได้ F1 = 94.87% ± 1.38% (SD แคบลงจาก ±1.56% ใน ver.2) ตามด้วย Random Forest 94.48% ± 1.02%",
        "ชุด Combined (TF-IDF + 25 HF): ใน ver.3 XGBoost ขึ้นนำเป็นอันดับ 1 ที่ F1 = 93.81% ± 1.10% (Accuracy 93.80%) และ Precision/Recall สมดุลมาก (93.61% vs 94.02%)",
    ],
    "cv_results_full/cv_summary.csv | cv_results_v3/cv_summary.csv (PyThaiNLP newmm + XGBoost)",
    "5-Fold หลัก",
)

visual_slide(
    "6. ผลวิเคราะห์ซ้ำ 3 Seeds × 5 Folds (15 รอบ/โมเดล): F1, AUC, Brier",
    "05_extra_3seeds_v2_vs_v3.png",
    [
        "ไฮไลต์สำคัญ: Linear SVM (Context / TF-IDF) บน ver.3 ทำ F1 สูงขึ้นเป็น 95.09% ± 1.08% (เทียบ ver.2 94.95% ± 1.62%), Accuracy 94.97% (+0.57%) และ SD แคบลงถึง 33%",
        "ROC-AUC ยังคงสูงระดับ ~0.987 (Linear SVM = 0.9868, Logistic Reg. = 0.9858) และ Brier Score ดีขึ้นจาก 0.0430 → 0.0416 แสดงว่าค่าความน่าจะเป็นแม่นยำขึ้นบนข้อมูล 50/50",
    ],
    "cv_results_extra/summary_real_only.csv | cv_results_v3_extra/summary_real_only.csv (seeds=42,7,2024)",
    "3-Seed CV",
)

visual_slide(
    "7. Confusion Matrix (OOF) และผล Hold-out Test จริง: ver.2 vs ver.3",
    "06_cm_and_holdout_v2_vs_v3.png",
    [
        "ซ้าย-กลาง: เมื่อปรับเป็น 50/50 (670/670) Confusion Matrix ของ Best Combined (XGBoost) สมดุลทั้งสองฝั่งมาก (FP = 43 [6.4%] vs FN = 40 [6.0%]) ไม่มีฝั่งใดหลุดเกินสัดส่วน",
        "ขวา: บน Hold-out Test จริง (ver.3 N=268, 50/50) Linear SVM (TF-IDF) ทำได้ถึง F1 = 94.81%, Accuracy = 94.78% (FP=8, FN=6) สูงกว่า ver.2 (93.71%, FN=8) อย่างชัดเจน",
    ],
    "cv_results_full/ & cv_results_v3/ (confusion_matrix_best_real_only.csv, holdout_test_results.csv)",
    "CM & Hold-out",
)

visual_slide(
    "8. ความแม่นยำรายแหล่งข้อมูล และเกณฑ์ความเสี่ยง 3 สี (เขียว/เหลือง/แดง)",
    "07_source_and_risk_v2_vs_v3.png",
    [
        "ซ้าย: บนแหล่งข้อมูลจริงที่ยากที่สุดอย่าง real_ocr (ภาพถ่าย SMS จริง) ver.3 แม่นขึ้นเป็น 94.32% (+0.43%) และ public_github 92.52% (+0.06%) ส่วน research_curated ลดจาก 98.13%→96.43% หลังตัด Scam ส่วนเกิน",
        "ขวา: เกณฑ์ 3 สี (<20% / 20–80% / ≥80%) ยังแยกความเสี่ยงได้คมชัดใน ver.3 — โซนเขียวมี Scam จริงเพียง 3.2%, โซนเหลือง 59.1%, และโซนแดง 95.9% (ใกล้เคียง ver.2 ที่ 3.0% / 50.4% / 96.4%)",
    ],
    "cv_results_extra/ & cv_results_v3_extra/ (per_source.csv, risk_levels.csv)",
    "แหล่ง & 3 สี",
)


# ==============================================================================
# SLIDE 10: SUMMARY, INTERPRETATION & NEXT STEPS
# ==============================================================================
s = prs.slides.add_slide(blank)
add_header_footer(s, "9. สรุปข้อค้นพบ: ทำไมผลเปลี่ยน และควรใช้ ver.2 หรือ ver.3?", "ข้อสรุป",
                  "SATI_cv_results.md | SATI_cv_results_v3.md | build_dataset_v3.py")

# Left column: Scientific Interpretation (Why metrics shifted)
rect(s, 0.55, 1.05, 6.00, 3.60, SOFT_T, border_color=TEAL, border_pt=1.2)
rect(s, 0.55, 1.05, 6.00, 0.46, TEAL)
tb(s, 0.72, 1.07, 5.68, 0.42, "ทำไมคะแนน ver.3 จึงน่าเชื่อถือและตอบกรรมการได้ดีขึ้น?", 13.5, True, "#FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=0)
tb(s, 0.72, 1.62, 5.68, 2.92, [
    "1. ตัดอคติจาก Class Imbalance ออกหมด: ver.2 มี Scam 55.6% (เฉพาะ research_curated มี Scam 264 vs Normal 164 และทายถูกง่าย 98.1%) ทำให้ค่า F1 รวมของ ver.2 สูงขึ้นเล็กน้อยจาก prior",
    "2. โมเดลหลัก (Linear SVM + TF-IDF) แกร่งขึ้นและนิ่งขึ้นจริง: 3-Seed F1 เพิ่มเป็น 95.09% ± 1.08% (SD แคบลง 33%) และ Hold-out Test พุ่งจาก 93.71% → 94.81%",
    "3. ข้อมูลจริงหน้างาน (real_ocr) แม่นขึ้นเป็น 94.32% (+0.43%) และความผิดพลาด FP/FN สมดุล (43 vs 40)",
], 12.2, False, NAVY, space_after=6)

# Right column: When to use ver.2 vs ver.3
rect(s, 6.78, 1.05, 6.00, 3.60, SOFT_B, border_color=BLUE, border_pt=1.2)
rect(s, 6.78, 1.05, 6.00, 0.46, BLUE)
tb(s, 6.95, 1.07, 5.68, 0.42, "แนวทางการเลือกใช้ ver.2 vs ver.3 ในโครงงาน SATI", 13.5, True, "#FFFFFF", anchor=MSO_ANCHOR.MIDDLE, space_after=0)
tb(s, 6.95, 1.62, 5.68, 2.92, [
    "• ใช้ ver.3 (50/50) เป็นชุดมาตรฐานหลักสำหรับเปรียบเทียบโมเดลในเล่ม: แฟร์ต่อทุกอัลกอริทึม (ทั้งตัวที่มีและไม่มี class_weight), รายงาน Accuracy/F1 โดยไม่ถูก prior เบี่ยงเบน",
    "• ใช้ ver.2 เป็นชุดข้อมูลเปรียบเทียบ (Ablation): แสดงให้กรรมการเห็นว่าแม้เปลี่ยนสัดส่วนจาก 44/56 → 50/50 ประสิทธิภาพของระบบยังคงเสถียรระดับ ~94–95% (Robust)",
    "• แนะนำโมเดลหลักขึ้นระบบ: Linear SVM (TF-IDF + Calibrated) สำหรับความแม่นสูงสุด (F1 95.09%) หรือ XGBoost (Combined) เมื่อต้องการใช้ 25 HF อธิบายเหตุผลร่วมด้วย",
], 12.2, False, NAVY, space_after=6)

# Bottom strip: Next Steps (3 cards)
next_steps = [
    ("ก้าวที่ 1: Blind Review (Cohen's κ)", "ให้ผู้ติดป้ายคนที่ 2 ตรวจ dataset/ver3/review_queue_v3.csv เพื่อยืนยันคุณภาพป้ายกำกับ (เป้า κ ≥ 0.80)", AMBER, SOFT_A),
    ("ก้าวที่ 2: ฝึก Final Production Model", "ฝึก Linear SVM / XGBoost บน ver.3 ทั้งชุด พร้อมบันทึก TF-IDF + Scaler + Calibrator + เกณฑ์ 3 สี", GREEN, SOFT_G),
    ("ก้าวที่ 3: อัปเดตเล่ม & นำขึ้นระบบ", "นำตารางเทียบ ver.1 → ver.2 → ver.3 ใส่บทที่ 4 และเชื่อมต่อ API ประเมินความเสี่ยงบนเว็บ/Android", NAVY, LIGHT),
]
for i, (nt, nb, col, bg) in enumerate(next_steps):
    nx = 0.55 + i * 4.14
    rect(s, nx, 4.90, 3.94, 1.98, bg, border_color=col, border_pt=1.2)
    rect(s, nx, 4.90, 0.10, 1.98, col)
    tb(s, nx + 0.22, 5.00, 3.60, 0.42, nt, 13.0, True, col, space_after=0)
    tb(s, nx + 0.22, 5.46, 3.60, 1.32, nb, 11.8, False, NAVY, space_after=2)

out_pptx = HERE / "SATI_ver3_vs_ver2.pptx"
prs.save(out_pptx)
print("Saved presentation:", out_pptx)
