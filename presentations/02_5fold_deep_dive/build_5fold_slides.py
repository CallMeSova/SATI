#!/usr/bin/env python3
"""สร้างสไลด์แยกเฉพาะเรื่อง 5-Fold Cross-Validation (10 หน้า)
โฟลเดอร์แยก: d:/SATI/5fold_deep_dive_slides/ (ไม่ทับ weekly_presentation)
เน้นกราฟิก โยงเส้นลูกศร คำอธิบายทีละขั้น และอ้างอิงเลขบรรทัดโค้ดจริง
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
CH = HERE / "charts"; CH.mkdir(exist_ok=True)
FULL = ROOT / "results/ver2/cv_5fold"

NAVY   = "#1E293B"
BLUE   = "#2563EB"
INDIGO = "#4F46E5"
GREEN  = "#16A34A"
TEAL   = "#0D9488"
AMBER  = "#D97706"
RED    = "#DC2626"
SLATE  = "#475569"
GREY   = "#94A3B8"
LIGHT  = "#F8FAFC"
SOFT_B = "#EFF6FF"
SOFT_G = "#F0FDF4"
SOFT_A = "#FFFBEB"
SOFT_R = "#FEF2F2"

plt.rcParams.update({
    "font.family": "Tahoma",
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 12,
    "axes.edgecolor": "#CBD5E1",
})
W, H = 12.8, 5.4


def save(fig, name):
    fig.savefig(CH / name, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, title, body_lines, color=BLUE, fill=LIGHT, sub=None, title_sz=10.5, body_sz=8.8, hdr_h=0.58):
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


def arrow(ax, x1, y1, x2, y2, color=NAVY, lw=2.0, style="-|>"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=style, color=color, lw=lw))


# ==============================================================================
# CHART 1: End-to-End 5-Fold Pipeline Flowchart (with loop dashed box)
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.0)

# Row 1: Data -> Prep -> Split
box(ax, 0.15, 3.75, 3.65, 2.0, "1. รับไฟล์ CSV", [
    "• sati_dataset_ml_ready_v2.csv",
    "• 2,219 แถว × 33 คอลัมน์",
    "• จริง 1,453 + สังเคราะห์ 766",
    "• Scam 55.6% / Normal 44.4%",
], color=NAVY, sub="run_sati_cv.py [L131-133]")

box(ax, 4.30, 3.75, 3.95, 2.0, "2. เตรียมคอลัมน์ & แท็ก", [
    "• y = df['label'], real_mask",
    "• hf_cols = คอลัมน์ขึ้นต้น 'hf_' (25 ตัว)",
    "• prep(): <URL>→tokurl, <OTP>→tokotp",
    "  ป้องกัน PyThaiNLP ฉีกแท็กขาด",
], color=BLUE, sub="prep() [L58-61], main() [L157-158]")

box(ax, 8.75, 3.75, 4.10, 2.0, "3. แบ่ง 5-Fold กันรั่ว", [
    "• StratifiedGroupKFold(5, seed=42)",
    "• จัดกลุ่มด้วย group_id (1,407 กลุ่ม)",
    "• assert train ∩ test = 0 กลุ่ม",
    "• ได้คู่ดัชนี (tr ~1,775, te ~444) × 5",
], color=INDIGO, sub="main() [L162-173]")

arrow(ax, 3.84, 4.75, 4.26, 4.75)
arrow(ax, 8.29, 4.75, 8.71, 4.75)

# Dashed Loop Container (Row 2 Left-to-Middle)
ax.add_patch(FancyBboxPatch((0.12, 0.18), 8.60, 2.98, boxstyle="round,pad=0.05", fc="#F0FDF4", ec=GREEN, lw=1.6, ls="--"))
ax.text(0.30, 2.95, "ลูปทำซ้ำครบ 5 รอบ (Fold i = 1 → 5)  ×  3 ชุดฟีเจอร์ (tfidf / hf / combined)  ×  5 โมเดล  =  75 ครั้ง",
        fontsize=9.3, fontweight="bold", color=GREEN, va="center")

box(ax, 0.30, 0.42, 2.55, 2.28, "4. สกัดฟีเจอร์ใหม่", [
    "• TF-IDF .fit(tr) เท่านั้น",
    "• HF: log1p + Scale(tr)",
    "• hstack() ต่อเวกเตอร์",
    "• คืน Xtr, Xte (ไม่รั่ว)",
], color=GREEN, fill="white", sub="build_features() [L93-111]", title_sz=9.8, body_sz=8.4)

box(ax, 3.15, 0.42, 2.55, 2.28, "5. ฝึก & ทายรอบที่ i", [
    "• clone(model) ใบใหม่",
    "• .fit(Xtr, y[tr])",
    "• p = .predict(Xte)",
    "• เติมลง oof[te] = p",
], color=TEAL, fill="white", sub="Loop [L182-185]", title_sz=9.8, body_sz=8.4)

box(ax, 6.00, 0.42, 2.55, 2.28, "6. วัดผลรอบที่ i", [
    "• all (~444 แถว)",
    "• real_only (~290 จริง)",
    "• Acc / Prec / Rec / F1",
    "• Scam = Positive",
], color=AMBER, fill="white", sub="metrics() [L114-116,186-189]", title_sz=9.8, body_sz=8.4)

arrow(ax, 2.88, 1.56, 3.12, 1.56, color=GREEN)
arrow(ax, 5.73, 1.56, 5.97, 1.56, color=GREEN)

# Elbow arrow from Step 3 down into top of Loop container (zero overlap with text)
ax.plot([10.80, 10.80, 4.42], [3.71, 3.45, 3.45], color=NAVY, lw=2.0)
arrow(ax, 4.42, 3.46, 4.42, 3.20, color=NAVY, lw=2.0)

# Loop-back arrow under boxes 6 -> 4
ax.plot([7.28, 7.28, 1.57], [0.38, 0.24, 0.24], color=GREEN, lw=1.4, ls=":")
arrow(ax, 1.57, 0.24, 1.57, 0.40, color=GREEN, lw=1.4)

# Step 7: Output & Aggregate (Row 2 Right)
box(ax, 9.15, 0.30, 3.70, 2.80, "7. สรุปผล & Hold-out", [
    "• ครบ 5 รอบ → ได้ F1 5 ค่า + oof ครบ",
    "• ทดสอบ Hold-out (train→test 291 จริง)",
    "• --aggregate คำนวณ Mean ± SD",
    "• สร้าง cv_summary.csv",
    "• สร้าง Confusion Matrix จาก oof",
    "• วัดความแม่นแยกรายแหล่งข้อมูล",
], color=NAVY, fill=SOFT_B, sub="main(--aggregate) [L135-155,191-200]", title_sz=10.2, body_sz=8.6)

arrow(ax, 8.76, 1.65, 9.12, 1.65, color=NAVY, lw=2.2)
save(fig, "01_end_to_end_flow.png")


# ==============================================================================
# CHART 2: Step 1 — CSV Anatomy & Concrete Trace of SMS_00989
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.0)

# Left panel: CSV 33 columns branching out
ax.text(0.15, 5.75, "ก) โครงสร้างไฟล์อินพุตและบทบาทของ 33 คอลัมน์", fontsize=11.5, fontweight="bold", color=NAVY)
box(ax, 0.15, 2.25, 2.30, 1.55, "CSV อินพุต", [
    "sati_dataset_",
    "ml_ready_v2.csv",
    "2,219 × 33",
], color=NAVY, fill=SOFT_B, hdr_h=0.45, title_sz=10.0, body_sz=8.6)

branches = [
    (3.15, 4.45, 2.95, 1.02, "text_masked (1 คอลัมน์)", ["เข้า prep() → TF-IDF (Context)"], GREEN, SOFT_G),
    (3.15, 3.22, 2.95, 1.02, "hf_01 – hf_25 (25 คอลัมน์)", ["ดึงผ่าน startswith('hf_') (Content)"], BLUE, SOFT_B),
    (3.15, 1.99, 2.95, 1.02, "label (1 คอลัมน์)", ["เก็บเป็น y (0=Normal, 1=Scam)"], AMBER, SOFT_A),
    (3.15, 0.30, 2.95, 1.48, "คอลัมน์กำกับ (6 ตัว — ห้ามเป็น X)", [
        "• group_id → แบ่ง 5-Fold กันรั่ว",
        "• source_type → สร้าง real_mask",
        "• split → ใช้ใน Hold-out Test",
    ], RED, SOFT_R),
]
for bx, by, bw, bh, bt, bl, bc, bf in branches:
    box(ax, bx, by, bw, bh, bt, bl, color=bc, fill=bf, hdr_h=0.40, title_sz=9.2, body_sz=8.2)
    ax.plot([2.48, 2.82, 2.82], [3.02, 3.02, by + bh / 2], color=bc, lw=1.6)
    arrow(ax, 2.82, by + bh / 2, bx - 0.03, by + bh / 2, color=bc, lw=1.6)

# Divider line
ax.plot([6.35, 6.35], [0.25, 5.85], color="#CBD5E1", lw=1.2, ls="--")

# Right panel: Real SMS_00989 trace
ax.text(6.60, 5.75, "ข) แกะเส้นทางข้อมูลจริง 1 แถว: SMS_00989 (Scam, real_ocr)", fontsize=11.5, fontweight="bold", color=NAVY)

box(ax, 6.60, 4.35, 6.25, 1.12, "1) ดิบจากคอลัมน์ text_masked (ใน CSV)", [
    "\"ต้อนรับสมาชิกใหม่! รับโปรฝากคุ้ม <NUMBER>% คลิกเลย <URL>\"",
], color=SLATE, fill=LIGHT, hdr_h=0.40, title_sz=9.5, body_sz=9.0)

box(ax, 6.60, 2.92, 6.25, 1.12, "2) หลังผ่าน prep() [L58-61] — แปลงแท็กกันถูกฉีก", [
    "\"ต้อนรับสมาชิกใหม่! รับโปรฝากคุ้ม toknum % คลิกเลย tokurl\"",
], color=BLUE, fill=SOFT_B, hdr_h=0.40, title_sz=9.5, body_sz=9.0)

# Step 3: token chips
ax.add_patch(FancyBboxPatch((6.60, 1.48), 6.25, 1.14, boxstyle="round,pad=0.04", fc=SOFT_G, ec=GREEN, lw=1.4))
ax.add_patch(FancyBboxPatch((6.60, 2.22), 6.25, 0.40, boxstyle="round,pad=0.02", fc=GREEN, ec="none"))
ax.text(6.74, 2.42, "3) หลังผ่าน thai_tokenizer() (newmm) [L64-65] → 13 โทเคน", fontsize=9.2, fontweight="bold", color="white", va="center")
toks_r1 = ["ต้อนรับ", "สมาชิก", "ใหม่", "!", "รับ", "โปร", "ฝาก", "คุ้ม"]
toks_r2 = ["toknum", "%", "คลิก", "เลย", "tokurl"]
tx = 6.75
for tk in toks_r1:
    tw = max(0.32, len(tk) * 0.115 + 0.18)
    ax.add_patch(FancyBboxPatch((tx, 1.85), tw, 0.28, boxstyle="round,pad=0.02", fc="white", ec=GREEN, lw=0.9))
    ax.text(tx + tw / 2, 1.99, tk, fontsize=8.4, ha="center", va="center", color=NAVY)
    tx += tw + 0.08
tx = 6.75
for tk in toks_r2:
    tw = max(0.36, len(tk) * 0.105 + 0.22)
    fc_c = "#FEF3C7" if tk.startswith("tok") else "white"
    ec_c = AMBER if tk.startswith("tok") else GREEN
    ax.add_patch(FancyBboxPatch((tx, 1.53), tw, 0.28, boxstyle="round,pad=0.02", fc=fc_c, ec=ec_c, lw=1.0))
    ax.text(tx + tw / 2, 1.67, tk, fontsize=8.4, fontweight="bold" if tk.startswith("tok") else "normal", ha="center", va="center", color=NAVY)
    tx += tw + 0.09

# Step 4: paired hf values
box(ax, 6.60, 0.30, 6.25, 0.90, "4) คู่กับค่า Content 25 ฟีเจอร์ (hf_01–hf_25) ของแถวเดียวกัน", [
    "char_len=70 | thai_ratio=0.53 | url_count=1 | kw_action=1 | ... (รวม 25 ค่า)",
], color=INDIGO, fill=LIGHT, hdr_h=0.38, title_sz=9.3, body_sz=8.6)

arrow(ax, 9.72, 4.31, 9.72, 4.08, color=BLUE)
arrow(ax, 9.72, 2.88, 9.72, 2.66, color=GREEN)
arrow(ax, 9.72, 1.44, 9.72, 1.24, color=INDIGO)
save(fig, "02_csv_and_prep.png")


# ==============================================================================
# CHART 3: Step 2 — StratifiedGroupKFold vs Random Split + 5-Fold Composition
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.0)

# Top-left: Bad random split
ax.add_patch(FancyBboxPatch((0.15, 3.35), 6.05, 2.50, boxstyle="round,pad=0.04", fc=SOFT_R, ec=RED, lw=1.4))
ax.add_patch(FancyBboxPatch((0.15, 5.35), 6.05, 0.50, boxstyle="round,pad=0.02", fc=RED, ec="none"))
ax.text(0.30, 5.60, "แบบผิด: สุ่มแบ่งทีละแถว (Random Split) → เกิด Data Leakage!", fontsize=10.0, fontweight="bold", color="white", va="center")
ax.add_patch(FancyBboxPatch((0.35, 4.55), 2.50, 0.58, boxstyle="round,pad=0.03", fc="white", ec=RED, lw=1.0))
ax.text(1.60, 4.84, "SMS_02 (GRP_c4ad)\n\"OTP = 130052 เป๋าตัง\"", fontsize=8.0, ha="center", va="center", color=NAVY)
ax.add_patch(FancyBboxPatch((0.35, 3.65), 2.50, 0.58, boxstyle="round,pad=0.03", fc="white", ec=RED, lw=1.0))
ax.text(1.60, 3.94, "SMS_03 (GRP_c4ad)\n\"OTP = 455419 เป๋าตัง\"", fontsize=8.0, ha="center", va="center", color=NAVY)
ax.add_patch(FancyBboxPatch((3.90, 4.55), 2.05, 0.58, boxstyle="round,pad=0.03", fc=BLUE, ec="none"))
ax.text(4.92, 4.84, "ไปอยู่ TRAIN", fontsize=9.2, fontweight="bold", color="white", ha="center", va="center")
ax.add_patch(FancyBboxPatch((3.90, 3.65), 2.05, 0.58, boxstyle="round,pad=0.03", fc=RED, ec="none"))
ax.text(4.92, 3.94, "หลุดไป TEST (รั่ว!)", fontsize=9.2, fontweight="bold", color="white", ha="center", va="center")
arrow(ax, 2.90, 4.84, 3.85, 4.84, color=BLUE)
arrow(ax, 2.90, 3.94, 3.85, 3.94, color=RED)

# Top-right: Good StratifiedGroupKFold
ax.add_patch(FancyBboxPatch((6.60, 3.35), 6.25, 2.50, boxstyle="round,pad=0.04", fc=SOFT_G, ec=GREEN, lw=1.4))
ax.add_patch(FancyBboxPatch((6.60, 5.35), 6.25, 0.50, boxstyle="round,pad=0.02", fc=GREEN, ec="none"))
ax.text(6.75, 5.60, "แบบที่ใช้ใน SATI: StratifiedGroupKFold(group_id) → รั่ว 0 กลุ่ม!", fontsize=10.0, fontweight="bold", color="white", va="center")
ax.add_patch(FancyBboxPatch((6.80, 3.65), 2.75, 1.48, boxstyle="round,pad=0.04", fc="white", ec=GREEN, lw=1.4))
ax.text(8.18, 4.88, "แพ็กเป็นก้อน: GRP_c4ad", fontsize=8.8, fontweight="bold", color=GREEN, ha="center", va="center")
ax.text(8.18, 4.42, "SMS_02: OTP = 130052 เป๋าตัง", fontsize=7.9, color=NAVY, ha="center", va="center")
ax.text(8.18, 3.96, "SMS_03: OTP = 455419 เป๋าตัง", fontsize=7.9, color=NAVY, ha="center", va="center")
ax.add_patch(FancyBboxPatch((10.35, 3.92), 2.25, 1.00, boxstyle="round,pad=0.03", fc=GREEN, ec="none"))
ax.text(11.48, 4.42, "ลง Fold เดียวกันทั้งหมด!\nassert ตรวจ: 0 ซ้อน", fontsize=8.8, fontweight="bold", color="white", ha="center", va="center")
arrow(ax, 9.60, 4.42, 10.30, 4.42, color=GREEN, lw=2.2)

# Bottom: Actual 5-Fold composition bars from fold_composition.csv
fc = pd.read_csv(FULL / "fold_composition.csv")
ax.text(0.15, 2.92, "ผลการแบ่งจริงทั้ง 5 Fold (จาก fold_composition.csv — รวม 2,219 แถว, 1,407 กลุ่ม, ข้อมูลจริง 1,453 แถว):",
        fontsize=10.5, fontweight="bold", color=NAVY)
for i, r in fc.iterrows():
    x0 = 0.15 + i * 2.57
    cw = 2.40
    real_n = int(r.test_real_n)
    aug_n = int(r.test_n) - real_n
    ax.add_patch(FancyBboxPatch((x0, 0.25), cw, 2.40, boxstyle="round,pad=0.04", fc=LIGHT, ec="#CBD5E1", lw=1.1))
    ax.add_patch(FancyBboxPatch((x0, 2.20), cw, 0.45, boxstyle="round,pad=0.02", fc=INDIGO, ec="none"))
    ax.text(x0 + cw / 2, 2.42, f"Fold {int(r.fold)}  (test = {int(r.test_n)})", fontsize=9.6, fontweight="bold", color="white", ha="center", va="center")
    # Mini stacked bar inside card
    bar_w = cw - 0.30
    w_real = bar_w * (real_n / r.test_n)
    ax.add_patch(FancyBboxPatch((x0 + 0.15, 1.66), w_real, 0.36, boxstyle="square,pad=0", fc=GREEN, ec="none"))
    ax.add_patch(FancyBboxPatch((x0 + 0.15 + w_real, 1.66), bar_w - w_real, 0.36, boxstyle="square,pad=0", fc=RED, alpha=0.75, ec="none"))
    ax.text(x0 + 0.15 + w_real / 2, 1.84, f"จริง {real_n}", fontsize=8.0, fontweight="bold", color="white", ha="center", va="center")
    ax.text(x0 + 0.15 + w_real + (bar_w - w_real) / 2, 1.84, f"สังฯ {aug_n}", fontsize=7.5, fontweight="bold", color="white", ha="center", va="center")
    ax.text(x0 + 0.15, 1.25, f"• train: {int(r.train_n):,} แถว", fontsize=8.6, color=NAVY, va="center")
    ax.text(x0 + 0.15, 0.90, f"• กลุ่มใน test: {int(r.test_groups)} กลุ่ม", fontsize=8.6, color=NAVY, va="center")
    ax.text(x0 + 0.15, 0.55, f"• สัดส่วน Scam: {r.test_scam_pct:.1f}%", fontsize=8.6, fontweight="bold", color=BLUE, va="center")
save(fig, "03_group_split_flow.png")


# ==============================================================================
# CHART 4: Step 3 — Inside build_features() (Anti-Leakage Feature Pipeline)
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.0)

# Input split boxes (left)
box(ax, 0.15, 3.55, 2.15, 1.85, "ฝั่งฝึก (tr)", [
    "1,775 แถว",
    "(4 ส่วน = 80%)",
    "1,125 กลุ่ม",
], color=BLUE, fill=SOFT_B, hdr_h=0.48, title_sz=10.2, body_sz=9.0)

box(ax, 0.15, 0.65, 2.15, 1.85, "ฝั่งทดสอบ (te)", [
    "444 แถว",
    "(1 ส่วน = 20%)",
    "282 กลุ่ม",
], color=RED, fill=SOFT_R, hdr_h=0.48, title_sz=10.2, body_sz=9.0)

# Upper Track: Context (TF-IDF)
ax.add_patch(FancyBboxPatch((2.75, 3.25), 6.25, 2.55, boxstyle="round,pad=0.05", fc=SOFT_B, ec=BLUE, lw=1.4))
ax.text(2.95, 5.56, "สายบน: Context (TF-IDF คำภาษาไทย)  [L68-73, L96-99]", fontsize=9.8, fontweight="bold", color=BLUE, va="center")

box(ax, 2.95, 3.50, 2.85, 1.80, "1) .fit(tr['text_prep'])", [
    "• ตัดคำ PyThaiNLP (newmm)",
    "• สร้างคลังคำ + น้ำหนัก IDF",
    "  จาก tr เท่านั้น!",
    "• 1-2 gram, min_df=2",
], color=BLUE, fill="white", hdr_h=0.44, title_sz=9.2, body_sz=8.2)

box(ax, 6.10, 3.50, 2.70, 1.80, "2) .transform(tr & te)", [
    "• แปลง tr → (1775, 5793)",
    "• แปลง te → (444, 5793)",
    "• *RF/XGB จำกัด 3,000 คำ",
    "• รูปแบบ csr_matrix",
], color=INDIGO, fill="white", hdr_h=0.44, title_sz=9.2, body_sz=8.2)
arrow(ax, 5.83, 4.40, 6.07, 4.40, color=BLUE)

# Lower Track: Content (25 Handcrafted)
ax.add_patch(FancyBboxPatch((2.75, 0.25), 6.25, 2.65, boxstyle="round,pad=0.05", fc=SOFT_G, ec=GREEN, lw=1.4))
ax.text(2.95, 2.66, "สายล่าง: Content (25 Handcrafted Features)  [L100-107]", fontsize=9.8, fontweight="bold", color=GREEN, va="center")

box(ax, 2.95, 0.50, 2.85, 1.88, "1) np.log1p + .fit(tr)", [
    "• ดึง tr[hf_cols] (1775, 25)",
    "• แปลง log(1+x) ลดความเบ้",
    "• StandardScaler().fit(tr)",
    "• *NB ใช้ MinMaxScaler(0-1)",
], color=GREEN, fill="white", hdr_h=0.44, title_sz=9.2, body_sz=8.2)

box(ax, 6.10, 0.50, 2.70, 1.88, "2) .transform(tr & te)", [
    "• สเกล te ด้วยค่า μ, σ จาก tr",
    "• *NB: np.clip(0, None)",
    "• แปลงเป็น csr_matrix",
    "• ขนาด (1775, 25) / (444, 25)",
], color=TEAL, fill="white", hdr_h=0.44, title_sz=9.2, body_sz=8.2)
arrow(ax, 5.83, 1.44, 6.07, 1.44, color=GREEN)

# Arrows from tr -> both fit boxes (solid) and te -> transform boxes (dashed!)
arrow(ax, 2.34, 4.48, 2.91, 4.48, color=BLUE, lw=2.0)
ax.plot([2.52, 2.52], [4.48, 1.75], color=BLUE, lw=1.8)
arrow(ax, 2.52, 1.75, 2.91, 1.75, color=BLUE, lw=1.8)

# te dashed arrows ONLY to transform (NEVER to fit!)
ax.plot([2.34, 2.62, 2.62, 7.45, 7.45], [1.15, 1.15, 0.08, 0.08, 0.46], color=RED, lw=1.6, ls="--")
arrow(ax, 7.45, 0.30, 7.45, 0.48, color=RED, lw=1.6)
ax.plot([2.62, 2.62, 7.45, 7.45], [1.15, 3.06, 3.06, 3.46], color=RED, lw=1.6, ls="--")
arrow(ax, 7.45, 3.25, 7.45, 3.48, color=RED, lw=1.6)
ax.text(4.55, 3.06, "te ข้ามขั้นตอน .fit() เสมอ → เข้า .transform() เท่านั้น (เส้นประ)",
        fontsize=8.3, fontweight="bold", color=RED, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=RED, lw=0.9))

# Right Merge Box: hstack()
box(ax, 9.50, 1.55, 3.35, 3.05, "ต่อเวกเตอร์: hstack() [L108-111]", [
    "นำเมทริกซ์มาวางต่อด้านข้าง:",
    "• tfidf อย่างเดียว: (1775, 5793)",
    "• hf อย่างเดียว:   (1775, 25)",
    "• combined (SVM/LR/NB):",
    "  Xtr=(1775, 5818), Xte=(444, 5818)",
    "• combined (XGBoost):",
    "  .toarray() → (1775, 3025)",
], color=NAVY, fill=LIGHT, hdr_h=0.52, title_sz=9.6, body_sz=8.4)

ax.plot([8.83, 9.20, 9.20], [4.40, 4.40, 3.45], color=INDIGO, lw=2.0)
arrow(ax, 9.20, 3.45, 9.46, 3.45, color=INDIGO, lw=2.0)
ax.plot([8.83, 9.20, 9.20], [1.44, 1.44, 2.55], color=TEAL, lw=2.0)
arrow(ax, 9.20, 2.55, 9.46, 2.55, color=TEAL, lw=2.0)
save(fig, "04_build_features_flow.png")


# ==============================================================================
# CHART 5: Step 4 — 3-Level Loop, clone(model) & OOF Assembly across 5 Folds
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.0)

# Left: 3-level nested loop box
ax.text(0.15, 5.75, "ก) โครงสร้างลูป 3 ชั้น [L178-190]", fontsize=11.0, fontweight="bold", color=NAVY)
ax.add_patch(FancyBboxPatch((0.15, 0.35), 4.55, 5.15, boxstyle="round,pad=0.05", fc=SOFT_B, ec=BLUE, lw=1.4))
ax.text(0.32, 5.22, "ลูปที่ 1: feat_set (3 ชุด: tfidf, hf, combined)", fontsize=9.0, fontweight="bold", color=BLUE)

ax.add_patch(FancyBboxPatch((0.35, 0.55), 4.15, 4.42, boxstyle="round,pad=0.05", fc=SOFT_A, ec=AMBER, lw=1.4))
ax.text(0.52, 4.72, "ลูปที่ 2: model (5 โมเดล: LR, NB, SVM, RF, XGB)", fontsize=8.7, fontweight="bold", color=AMBER)
ax.text(0.52, 4.42, "จองอาเรย์ว่าง: oof = np.zeros(2219)", fontsize=8.3, color=NAVY)

ax.add_patch(FancyBboxPatch((0.55, 1.25), 3.75, 2.95, boxstyle="round,pad=0.05", fc=SOFT_G, ec=GREEN, lw=1.5))
ax.text(0.72, 3.95, "ลูปที่ 3: วนครบ 5 Fold (i = 1..5)", fontsize=9.0, fontweight="bold", color=GREEN)
loop_lines = [
    "1) build_features(tr, te) → Xtr, Xte",
    "2) clone(model) สร้างโมเดลใบใหม่",
    "   (ไม่จำน้ำหนักค้างจากรอบก่อน)",
    "3) .fit(Xtr, y[tr]).predict(Xte) → p",
    "4) oof[te] = p  (เสียบคำทายลงช่อง)",
    "5) metrics() วัดทั้ง all และ real_only",
]
for idx, ln in enumerate(loop_lines):
    ax.text(0.72, 3.55 - idx * 0.37, ln, fontsize=8.4, color=NAVY, va="center")

ax.text(0.52, 0.85, "จบ 5 รอบ → บันทึก oof_*.npy + รัน Hold-out", fontsize=8.4, fontweight="bold", color=NAVY)

# Right: Visual 5-Fold -> OOF Assembly -> real_mask filter
ax.text(5.15, 5.75, "ข) กลไกเติมคำทายลง oof[te] = p จนครบ 2,219 แถว (ไม่รั่วแม้แต่แถวเดียว)", fontsize=10.8, fontweight="bold", color=NAVY)
fold_ns = [444, 444, 444, 444, 443]
for f in range(5):
    yy = 4.88 - f * 0.68
    ax.text(5.15, yy + 0.18, f"Fold {f+1}", fontsize=9.2, fontweight="bold", color=NAVY, va="center")
    for k in range(5):
        bx = 5.95 + k * 1.08
        is_te = (k == f)
        fc_c = RED if is_te else BLUE
        ax.add_patch(FancyBboxPatch((bx, yy), 0.98, 0.38, boxstyle="round,pad=0.02", fc=fc_c, ec="none", alpha=0.90))
        ax.text(bx + 0.49, yy + 0.19, f"te ({fold_ns[k]})" if is_te else "tr", fontsize=8.0, fontweight="bold", color="white", ha="center", va="center")
    # Arrow from red block down to OOF bar
    red_cx = 5.95 + f * 1.08 + 0.49
    ax.annotate("", xy=(11.72, yy + 0.19), xytext=(11.35, yy + 0.19), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4))
    ax.text(11.80, yy + 0.19, f"→ oof[te{f+1}]", fontsize=8.4, fontweight="bold", color=RED, va="center")

# Assembled OOF strip
ax.add_patch(FancyBboxPatch((5.15, 1.15), 7.65, 0.65, boxstyle="round,pad=0.03", fc=LIGHT, ec=NAVY, lw=1.5))
ax.text(5.28, 1.62, "อาเรย์ oof สมบูรณ์ (2,219 แถว — ทุกแถวถูกทายโดยโมเดลที่ไม่เคยเห็นตอนฝึก):", fontsize=8.5, fontweight="bold", color=NAVY, va="center")
for k in range(5):
    bx = 5.30 + k * 1.48
    ax.add_patch(FancyBboxPatch((bx, 1.22), 1.40, 0.28, boxstyle="round,pad=0.01", fc=GREEN, ec="none", alpha=0.88))
    ax.text(bx + 0.70, 1.36, f"te{k+1} ({fold_ns[k]})", fontsize=7.8, fontweight="bold", color="white", ha="center", va="center")

# Arrow down to real_mask filter
arrow(ax, 8.95, 1.12, 8.95, 0.85, color=NAVY, lw=1.8)
ax.add_patch(FancyBboxPatch((5.15, 0.25), 7.65, 0.56, boxstyle="round,pad=0.03", fc=SOFT_G, ec=GREEN, lw=1.3))
ax.text(8.98, 0.53, "กรองด้วย real_mask → เหลือ 1,453 แถวจริง (real_only) → ทำ Confusion Matrix + วัดผลรายแหล่ง",
        fontsize=8.8, fontweight="bold", color=GREEN, ha="center", va="center")
save(fig, "05_5fold_loop_oof.png")


# ==============================================================================
# CHART 6: Step 5 — Actual 5-Fold F1 Bars + Aggregate Outputs Flow
# ==============================================================================
d_tf = pd.read_csv(FULL / "cv_fold_results_tfidf.csv")
d_cb = pd.read_csv(FULL / "cv_fold_results_combined.csv")
svm_f1 = d_tf[(d_tf.scope == "real_only") & (d_tf.model == "Linear SVM")].sort_values("fold").f1.values * 100
xgb_f1 = d_cb[(d_cb.scope == "real_only") & (d_cb.model == "XGBoost")].sort_values("fold").f1.values * 100

fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.18)

# Left: Real 5-Fold bar chart comparing SVM(TF-IDF) and XGB(Combined)
ax = fig.add_subplot(gs[0])
x = np.arange(5); w = 0.36
b1 = ax.bar(x - w / 2, svm_f1, w, color=BLUE, label=f"Linear SVM + TF-IDF  (เฉลี่ย {svm_f1.mean():.2f} ± {svm_f1.std(ddof=1):.2f}%)")
b2 = ax.bar(x + w / 2, xgb_f1, w, color=GREEN, label=f"XGBoost + Combined  (เฉลี่ย {xgb_f1.mean():.2f} ± {xgb_f1.std(ddof=1):.2f}%)")
ax.axhline(svm_f1.mean(), color=BLUE, ls="--", lw=1.5, alpha=0.8)
ax.axhline(xgb_f1.mean(), color=GREEN, ls="--", lw=1.5, alpha=0.8)
for b in b1:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"{b.get_height():.2f}", ha="center", fontsize=8.8, fontweight="bold", color=BLUE)
for b in b2:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"{b.get_height():.2f}", ha="center", fontsize=8.8, fontweight="bold", color=GREEN)
ax.set_xticks(x); ax.set_xticklabels([f"Fold {i}" for i in range(1, 6)], fontsize=11)
ax.set_ylim(90, 99.8); ax.set_ylabel("F1 บนแถวจริง (real_only, %)", fontsize=11)
ax.set_title("ผล F1 รายรอบจริงครบทั้ง 5 Fold (seed 42)", fontsize=12.5, fontweight="bold", pad=28)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=1, fontsize=8.8)

# Right: --aggregate diagram
ax2 = fig.add_subplot(gs[1]); ax2.axis("off"); ax2.set_xlim(0, 6.2); ax2.set_ylim(0, 6.0)
ax2.text(0.1, 5.75, "โหมด --aggregate รวมผลอย่างไร [L135-155]", fontsize=11.0, fontweight="bold", color=NAVY)
box(ax2, 0.1, 4.30, 5.9, 1.15, "ไฟล์อินพุตหลังจบ 5 Fold", [
    "• cv_fold_results_{tfidf,hf,combined}.csv",
    "• oof_{feat}_{model}.npy  +  holdout_test_*.csv",
], color=SLATE, fill=LIGHT, hdr_h=0.40, title_sz=9.4, body_sz=8.4)

arrow(ax2, 3.05, 4.26, 3.05, 3.85, color=NAVY, lw=2.0)

outs = [
    (2.85, "1) cv_summary.csv", "groupby → .agg(['mean','std']) ได้ค่าเฉลี่ย ± SD (ddof=1)", BLUE),
    (1.90, "2) holdout_test_results.csv", "รวมผล Hold-out (291 แถวจริง) พร้อม TN, FP, FN, TP", INDIGO),
    (0.95, "3) confusion_matrix_best_real_only.csv", "โหลด oof โมเดล combined ดีสุด → TN=626, FP=44, FN=36, TP=747", GREEN),
    (0.05, "4) per_source_best.csv", "วัดความแม่นรายแหล่ง: github 93.1%, ocr 93.9%, curated 97.4%", AMBER),
]
for yy, tt, dd, cc in outs:
    ax2.add_patch(FancyBboxPatch((0.1, yy), 5.9, 0.80, boxstyle="round,pad=0.03", fc=LIGHT, ec=cc, lw=1.2))
    ax2.add_patch(FancyBboxPatch((0.1, yy), 0.14, 0.80, boxstyle="square,pad=0", fc=cc, ec="none"))
    ax2.text(0.36, yy + 0.54, tt, fontsize=9.1, fontweight="bold", color=cc, va="center")
    ax2.text(0.36, yy + 0.22, dd, fontsize=8.0, color=NAVY, va="center")
save(fig, "06_5fold_results_agg.png")


# ==============================================================================
# CHART 7: Step 6 — From 5-Fold CV -> Hold-out Test -> Production Model
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.0)

box(ax, 0.15, 1.45, 3.85, 4.20, "ขั้นที่ 1: 5-Fold Group CV", [
    "เป้าหมาย: ตรวจความนิ่ง & เลือกโมเดล",
    "• แบ่ง 2,219 แถวเป็น 5 ส่วนตาม group_id",
    "• วนฝึก 5 รอบเพื่อดู Mean ± SD",
    "• ผลที่ได้ (real_only):",
    "  - Linear SVM (TF-IDF): 95.67 ± 1.56%",
    "  - XGBoost (Combined): 94.39 ± 0.98%",
    "• SD ต่ำกว่า 2% ทุกตัว → Dataset นิ่ง!",
    "• *โมเดล 5 ตัวนี้ยังไม่นำไป Deploy*",
], color=BLUE, fill=SOFT_B, sub="run_sati_cv.py [L162-190]", title_sz=10.5, body_sz=8.7)

box(ax, 4.55, 1.45, 3.85, 4.20, "ขั้นที่ 2: Hold-out Test", [
    "เป้าหมาย: สอบจริงยืนยันไม่ Overfit",
    "• ใช้คอลัมน์ split ที่แบ่งตายตัว:",
    "  - train = 1,711 แถว (ฝึก 1 ครั้ง)",
    "  - test  = 291 แถวจริง 100% (สอบ 1 ครั้ง)",
    "• ผลจริง (holdout_test_results.csv):",
    "  - XGBoost (Combined): F1 94.60%",
    "  - Random Forest (Comb.): F1 94.41%",
    "• สอดคล้องกับ CV (~95% vs ~94%)",
], color=AMBER, fill=SOFT_A, sub="run_sati_cv.py [L176-177, L191-197]", title_sz=10.5, body_sz=8.7)

box(ax, 8.95, 1.45, 3.90, 4.20, "ขั้นที่ 3: โมเดลขึ้นระบบจริง", [
    "เป้าหมาย: เสิร์ฟ API เว็บ & Android",
    "• ฝึกโมเดลสุดท้ายใหม่เพียง 1 ตัว",
    "  ด้วยชุดฝึกที่เลือก (เช่น train+val)",
    "• บันทึก 3 อย่างคู่กัน (ห้ามแยก!):",
    "  1) TfidfVectorizer ที่ fit แล้ว",
    "  2) StandardScaler ที่ fit แล้ว",
    "  3) โมเดลที่ Calibrate แล้ว + เกณฑ์ 3 สี",
    "• ใช้ preprocess เดียวกันตอน Inference",
], color=GREEN, fill=SOFT_G, sub="Production Deployment (Proposal 1.4.2)", title_sz=10.5, body_sz=8.7)

arrow(ax, 4.04, 3.55, 4.51, 3.55, color=NAVY, lw=2.4)
arrow(ax, 8.44, 3.55, 8.91, 3.55, color=NAVY, lw=2.4)

# Bottom comparison callout strip
ax.add_patch(FancyBboxPatch((0.15, 0.25), 12.70, 0.85, boxstyle="round,pad=0.04", fc=LIGHT, ec=NAVY, lw=1.2))
ax.text(6.50, 0.68, "จำง่ายๆ ตอนสอบ:   5-Fold CV = \"คัดตัวและเช็กความนิ่ง\"   →   Hold-out = \"สอบจริงยืนยันผล\"   →   Final Fit = \"ฝึก 1 ตัวไปขึ้นแอป\"",
        fontsize=11.0, fontweight="bold", color=NAVY, ha="center", va="center")
save(fig, "07_cv_to_production.png")


# ==============================================================================
# CHART 8: Extension in run_sati_extra.py (3 Seeds × 5 Folds + Probability)
# ==============================================================================
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.0)

# Left: 3 Seeds stacked
ax.text(0.15, 5.75, "1) รันซ้ำ 3 Seeds (รวม 15 รอบ/โมเดล) [L68-71]", fontsize=10.5, fontweight="bold", color=NAVY)
for idx, (sd_val, cc) in enumerate([(42, BLUE), (7, INDIGO), (2024, TEAL)]):
    yy = 4.30 - idx * 1.45
    ax.add_patch(FancyBboxPatch((0.15, yy), 3.30, 1.15, boxstyle="round,pad=0.04", fc=LIGHT, ec=cc, lw=1.4))
    ax.add_patch(FancyBboxPatch((0.15, yy + 0.72), 3.30, 0.43, boxstyle="round,pad=0.02", fc=cc, ec="none"))
    ax.text(0.30, yy + 0.93, f"Seed = {sd_val}  (5-Fold Group CV)", fontsize=9.2, fontweight="bold", color="white", va="center")
    ax.text(0.30, yy + 0.38, "ตัดคำไว้ใน df['toks'] ล่วงหน้า\n→ สุ่มแบ่งกลุ่มใหม่ทุก seed", fontsize=8.3, color=NAVY, va="center")
    ax.plot([3.48, 3.90], [yy + 0.58, yy + 0.58], color=cc, lw=1.8)

ax.plot([3.90, 3.90], [1.98, 4.88], color=NAVY, lw=1.8)
arrow(ax, 3.90, 3.43, 4.38, 3.43, color=NAVY, lw=2.2)

# Center: Calibrated predict_proba engine
box(ax, 4.42, 1.50, 3.55, 3.95, "2) ออกค่า % ทุกโมเดล", [
    "• 5 โมเดล × 3 ชุด (context/",
    "  content/both) × 15 รอบ",
    "• จุดเปลี่ยนสำคัญ [L64]:",
    "  LinearSVC ถูกครอบด้วย",
    "  CalibratedClassifierCV(cv=3)",
    "• เรียก .predict_proba()[:, 1]",
    "  ได้ค่า P(scam) 0.00–1.00",
    "• วัดเฉพาะ real_only เท่านั้น",
], color=AMBER, fill=SOFT_A, sub="run_sati_extra.py [L61-86]", title_sz=10.2, body_sz=8.6)

# Right: 4 output deliverables
ax.text(8.45, 5.75, "3) เอาต์พุตตอบคอมเมนต์สอบ (cv_results_extra/)", fontsize=10.5, fontweight="bold", color=NAVY)
delivs = [
    (4.35, "summary_real_only.csv [L88-89]", "เฉลี่ย 15 รอบ: F1 ± SD, AUC (0.98–0.99), Brier score", BLUE),
    (3.15, "calibration_bins + risk_levels [L93-109]", "เฉลี่ย OOF prob ข้าม 3 seed → ทดสอบเกณฑ์ 3 สี เขียว/เหลือง/แดง", GREEN),
    (1.95, "top_false_negative / positive [L111-119]", "คัด 15 แถว FN/FP ที่พลาดมั่นใจสุด + แยกรายแหล่ง (per_source)", RED),
    (0.75, "top_features_lr + meta.json [L122-130]", "น้ำหนัก lr.coef_[0] ฝั่ง Scam vs Normal + จำนวน TF-IDF (6,858)", INDIGO),
]
for yy, tt, dd, cc in delivs:
    ax.add_patch(FancyBboxPatch((8.45, yy), 4.40, 1.00, boxstyle="round,pad=0.04", fc=LIGHT, ec=cc, lw=1.3))
    ax.add_patch(FancyBboxPatch((8.45, yy), 0.15, 1.00, boxstyle="square,pad=0", fc=cc, ec="none"))
    ax.text(8.72, yy + 0.70, tt, fontsize=8.8, fontweight="bold", color=cc, va="center")
    ax.text(8.72, yy + 0.28, dd, fontsize=8.0, color=NAVY, va="center")
    ax.plot([8.00, 8.22, 8.22], [3.43, 3.43, yy + 0.50], color=cc, lw=1.5)
    arrow(ax, 8.22, yy + 0.50, 8.42, yy + 0.50, color=cc, lw=1.5)

# Bottom strip
ax.add_patch(FancyBboxPatch((0.15, 0.12), 12.70, 0.45, boxstyle="round,pad=0.02", fc=SOFT_B, ec="#BFDBFE", lw=1.0))
ax.text(6.50, 0.34, "สรุป: run_sati_cv.py = เช็กตาม Proposal (1 seed + Hold-out)   |   run_sati_extra.py = เจาะลึกตอบกรรมการ (3 seeds + % ความเสี่ยง + Error + Top Features)",
        fontsize=8.8, fontweight="bold", color=NAVY, ha="center", va="center")
save(fig, "08_extra_3seeds_flow.png")


# ==============================================================================
# BUILD STANDALONE PPTX (10 SLIDES)
# ==============================================================================
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]
FONT = "Tahoma"


def rgb(h):
    h = h.lstrip("#")
    return RGBColor(int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16))


def tb(slide, x, y, w, h, text, size=16, bold=False, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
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
        p.space_after = Pt(3)
    return box_s


def rect(slide, x, y, w, h, color):
    s = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(color)
    s.line.fill.background()
    return s


def visual_slide(title, img, caption_lines, ref_text, tag=None):
    s = prs.slides.add_slide(blank)
    num = len(prs.slides)
    rect(s, 0, 0, 13.333, 0.12, BLUE)
    tb(s, 0.55, 0.24, 10.6, 0.72, title, 26, True, NAVY)
    if tag:
        tb(s, 11.1, 0.34, 1.7, 0.45, tag, 13, True, BLUE, PP_ALIGN.RIGHT)

    # Insert chart cleanly centered
    s.shapes.add_picture(str(CH / img), Inches(0.6), Inches(1.00), height=Inches(4.70))
    pic = s.shapes[-1]
    if pic.width > Inches(12.2):
        ratio = Inches(12.2) / pic.width
        pic.width = Inches(12.2)
        pic.height = int(pic.height * ratio)
    pic.left = int((prs.slide_width - pic.width) / 2)
    pic.top = int(Inches(1.00) + (Inches(4.72) - pic.height) / 2)

    # Bottom explanation box (separate from graphic!)
    rect(s, 0.55, 5.82, 12.23, 1.15, LIGHT)
    rect(s, 0.55, 5.82, 0.08, 1.15, BLUE)
    tb(s, 0.76, 5.85, 11.9, 1.10, caption_lines, 14.5, False, NAVY, anchor=MSO_ANCHOR.MIDDLE)

    # Reference footer bar
    tb(s, 0.55, 7.05, 11.0, 0.32, f"อ้างอิง: {ref_text}", 10.5, False, SLATE)
    tb(s, 11.7, 7.05, 1.1, 0.32, f"{num} / 10", 10.5, True, GREY, PP_ALIGN.RIGHT)
    return s


# Slide 1: Cover
s = prs.slides.add_slide(blank)
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, 0.85, 3.65, 2.5, 0.07, AMBER)
tb(s, 0.85, 1.75, 11.6, 1.75, "SATI: เจาะลึกขั้นตอน 5-Fold Cross-Validation", 42, True, "#FFFFFF")
tb(s, 0.85, 3.92, 11.6, 1.30, [
    "อธิบายตั้งแต่รับไฟล์ CSV → แบ่ง Fold กันรั่ว → สกัดฟีเจอร์ → วนฝึก 5 รอบ → สรุปผล",
    "พร้อมแผนภาพโยงเส้น อ้างอิงเลขบรรทัดโค้ด และตัวเลขจากการรันจริง",
], 20, False, "#CBD5E1")
tb(s, 0.85, 6.25, 11.6, 0.75, [
    "โค้ดหลัก: run_sati_cv.py และ run_sati_extra.py  |  ชุดข้อมูล: sati_dataset_ml_ready_v2.csv (2,219 แถว, 1,407 กลุ่ม)",
    "อ้างอิงโครงงาน SATI — Proposal หัวข้อ 1.4.2.5 (Stratified Group 5-Fold Cross-Validation)",
], 13.5, False, "#94A3B8")

# Slides 2–9: Visual Flowchart Slides
visual_slide(
    "1. ภาพรวมทั้งระบบ: จากไฟล์ CSV สู่ผล 5-Fold",
    "01_end_to_end_flow.png",
    [
        "กระบวนการทั้งหมดแบ่งเป็น 7 ขั้น: โหลด CSV → เตรียมแท็ก → แบ่ง 5 กลุ่มกันรั่ว → วนลูปสกัด/ฝึก/วัดผลครบ 5 รอบ → รวมผล Mean ± SD และตรวจ Hold-out",
        "จุดสำคัญที่สุดคือกรอบเส้นประสีเขียว: ทุกอย่างที่ต้อง 'เรียนรู้จากข้อมูล' (TF-IDF, Scaler, โมเดล) ถูกสร้างและ fit ใหม่ภายในแต่ละรอบจากฝั่ง train เท่านั้น",
    ],
    "run_sati_cv.py [L119-200] | Proposal หัวข้อ 1.4.2.5",
    "ภาพรวม",
)

visual_slide(
    "2. ขั้นที่ 1 — รับ CSV, คัดคอลัมน์ และแกะข้อมูลจริง SMS_00989",
    "02_csv_and_prep.png",
    [
        "ซ้าย: จาก 33 คอลัมน์ใน CSV ดึงเข้าโมเดลเฉพาะ text_masked (Context) + hf_01–hf_25 (Content) ส่วนอีก 6 คอลัมน์ใช้กำกับ/แบ่งชุด/กรอง real_mask เท่านั้น",
        "ขวา: ตัวอย่าง SMS_00989 ผ่าน prep() แปลง <URL>→tokurl และ <NUMBER>→toknum ก่อนตัดคำ PyThaiNLP (newmm) เพื่อให้แท็กไม่ถูกฉีกเป็น 3 ชิ้น",
    ],
    "run_sati_cv.py [L51-65, L131-133, L157-158] | dataset/sati_dataset_ml_ready_v2.csv",
    "ขั้นที่ 1",
)

visual_slide(
    "3. ขั้นที่ 2 — แบ่ง 5-Fold แบบ Stratified Group กัน Data Leakage",
    "03_group_split_flow.png",
    [
        "บน: เปรียบเทียบสุ่มแบ่งทีละแถว (ข้อความเทมเพลตเดียวกันหลุดไปทั้ง train/test) กับ StratifiedGroupKFold ที่ล็อกทั้ง group_id ลง fold เดียวกัน + assert ตรวจ 0 ซ้อน",
        "ล่าง: ผลแบ่งจริงทุก fold มีขนาดเท่ากัน (~444 แถว, 281–282 กลุ่ม) และสัดส่วน Scam เท่ากัน (55.4–55.6%) ความต่างของผลจึงไม่ได้มาจากสัดส่วนคลาส",
    ],
    "run_sati_cv.py [L162-173] | cv_results_full/fold_composition.csv | Kapoor & Narayanan (2023)",
    "ขั้นที่ 2",
)

visual_slide(
    "4. ขั้นที่ 3 — หัวใจกันรั่วใน build_features(): สกัดและต่อเวกเตอร์ทุกรอบ",
    "04_build_features_flow.png",
    [
        "สายบน (TF-IDF) และสายล่าง (25 ฟีเจอร์ผ่าน log1p + Scaler) ต่าง .fit() จาก tr (1,775 แถว) เท่านั้น ส่วน te (เส้นประแดง) ข้าม .fit() ไปเข้า .transform() ตรงๆ",
        "สุดท้ายใช้ scipy.sparse.hstack() ต่อเวกเตอร์สองสายด้านข้าง → ได้เมทริกซ์จริง (1775, 5818) สำหรับ SVM/LR/NB และ (1775, 3025) สำหรับ XGBoost",
    ],
    "run_sati_cv.py [L68-73, L93-111] | scikit-learn TfidfVectorizer, StandardScaler, MinMaxScaler",
    "ขั้นที่ 3",
)

visual_slide(
    "5. ขั้นที่ 4 — ลูป 3 ชั้นทำซ้ำครบ 5 รอบ: clone(model) และเติม oof[te]",
    "05_5fold_loop_oof.png",
    [
        "ซ้าย: ลูป 3 ชั้น (3 ชุดฟีเจอร์ × 5 โมเดล × 5 Fold = 75 รอบ) ใช้ clone(model) สร้างโมเดลใบใหม่ทุกรอบเพื่อไม่ให้จำน้ำหนักค้างจาก fold ก่อนหน้า",
        "ขวา: แต่ละรอบเอาคำทาย p ของ test fold ไปเสียบลง oof[te] จนครบ 2,219 แถว โดยทุกแถวถูกทายแบบไม่เคยเห็นตอนฝึก แล้วกรองด้วย real_mask เหลือ 1,453 แถวจริง",
    ],
    "run_sati_cv.py [L175-200] | sklearn.base.clone",
    "ขั้นที่ 4",
)

visual_slide(
    "6. ขั้นที่ 5 — ผลจริงครบ 5 รอบ และโหมด --aggregate รวมผลสรุป",
    "06_5fold_results_agg.png",
    [
        "ซ้าย: ผลจริงบนแถวจริงทั้ง 5 รอบ — Linear SVM+TF-IDF ได้ 95.67 ± 1.56% ส่วน XGBoost+Combined ได้ 94.39 ± 0.98% (SD ต่ำกว่า 2% ทั้งคู่ = นิ่งมาก)",
        "ขวา: --aggregate นำไฟล์ 5 รอบมาหา Mean ± SD ลง cv_summary.csv และโหลด oof_*.npy สร้าง Confusion Matrix (TN=626, FP=44, FN=36, TP=747) + แยกรายแหล่ง",
    ],
    "run_sati_cv.py [L135-155] | cv_results_full/cv_fold_results_*.csv, cv_summary.csv",
    "ขั้นที่ 5",
)

visual_slide(
    "7. ขั้นที่ 6 — เชื่อม 5-Fold CV สู่ Hold-out Test และโมเดลขึ้นระบบจริง",
    "07_cv_to_production.png",
    [
        "5-Fold CV ไม่ได้เอา 1 ใน 5 โมเดลไป Deploy แต่ใช้เพื่อ 'พิสูจน์ว่า Dataset นิ่ง + คัดเลือกโมเดล' จากนั้นตรวจซ้ำบน Hold-out จริง 291 แถว (สอดคล้องกัน ~94–95%)",
        "ตอนขึ้นระบบจริง (เว็บ/Android): ฝึกโมเดลสุดท้ายใหม่ 1 ตัว และต้องเซฟ TF-IDF + Scaler + โมเดล + เกณฑ์ 3 สี คู่กัน พร้อมใช้ preprocess เดียวกันเป๊ะ",
    ],
    "run_sati_cv.py [L176-177, L191-197] | cv_results_full/holdout_test_results.csv | Proposal 1.4.2",
    "ขั้นที่ 6",
)

visual_slide(
    "8. ขยายผลใน run_sati_extra.py — ซ้ำ 3 Seeds + Probability + ตอบกรรมการ",
    "08_extra_3seeds_flow.png",
    [
        "ต่อยอดจาก run_sati_cv.py โดยรันซ้ำ 3 seeds (42, 7, 2024) รวม 15 รอบ/โมเดล และครอบ CalibratedClassifierCV ให้ Linear SVM ออกค่า % (predict_proba) ได้ทุกตัว",
        "ได้หลักฐานครบตอบทุกคอมเมนต์สอบ: เทียบ Context/Content/ต่อเวกเตอร์ (อ.จิ๊ก), AUC/Brier + เกณฑ์ 3 สี เขียว/เหลือง/แดง (อ.น้ำฝน), Error Analysis และ Top Features",
    ],
    "run_sati_extra.py [L28-131] | cv_results_extra/ | Platt (1999) Calibration",
    "ส่วนขยาย",
)

# Slide 10: Q&A & Full References Card Layout
s = prs.slides.add_slide(blank)
rect(s, 0, 0, 13.333, 0.12, BLUE)
tb(s, 0.55, 0.24, 10.6, 0.72, "9. Q&A เตรียมตอบกรรมการ & รายการอ้างอิงทั้งหมด", 26, True, NAVY)
tb(s, 11.1, 0.34, 1.7, 0.45, "สรุป & อ้างอิง", 13, True, BLUE, PP_ALIGN.RIGHT)

qas = [
    ("Q1: 5-Fold ได้โมเดล 5 ตัว ตอนขึ้นแอปใช้ตัวไหน?", BLUE, [
        "A: ไม่ใช้ 1 ใน 5 ตัวนั้นครับ 5-Fold ใช้คัดโมเดลและเช็กความนิ่งเท่านั้น",
        "พอเลือกได้แล้วจะฝึกโมเดลสุดท้ายใหม่ 1 ตัวบนชุดฝึกทั้งหมดไปขึ้นระบบ",
    ]),
    ("Q2: ทำไมไม่ fit TF-IDF ทีเดียวนอกลูป จะได้เร็วขึ้น?", RED, [
        "A: จะเกิด Data Leakage ทันที เพราะคลังคำและค่า IDF แอบรู้ข้อมูลฝั่ง test",
        "จึงต้องเรียก build_features() เพื่อ .fit() เฉพาะ tr ใหม่ทุกรอบ (L93-111)",
    ]),
    ("Q3: ทำไม OOF ครบ 1,453 แถวจึงสร้าง Confusion Matrix ได้โดยไม่รั่ว?", GREEN, [
        "A: เพราะทุกแถวใน oof ถูกทำนายในรอบที่แถวนั้น (และทั้ง group_id) อยู่ในฝั่ง test",
        "โมเดลรอบนั้นจึงไม่เคยเห็นแถวนี้ตอนฝึกเลย (run_sati_cv.py L185)",
    ]),
    ("Q4: 5-Fold ยืนยันได้ไหมว่า Label ใน Dataset ถูกต้อง 100%?", AMBER, [
        "A: ไม่ได้ครับ 5-Fold วัดความนิ่งและสัญญาณแยกคลาส ถ้าป้ายผิดตั้งแต่ต้น",
        "ทุก fold จะผิดตามกัน จึงต้องทำ Blind Review + Cohen's κ (review_queue.csv)",
    ]),
]
for i, (q, col, ans) in enumerate(qas):
    r, c = i // 2, i % 2
    x = 0.55 + c * 6.22
    y = 1.08 + r * 1.92
    rect(s, x, y, 6.00, 1.72, LIGHT)
    rect(s, x, y, 0.10, 1.72, col)
    tb(s, x + 0.24, y + 0.10, 5.65, 0.45, q, 14.5, True, col)
    tb(s, x + 0.24, y + 0.58, 5.65, 1.08, ans, 13.0, False, NAVY)

# References box at bottom
rect(s, 0.55, 5.05, 12.23, 1.92, SOFT_B)
rect(s, 0.55, 5.05, 0.10, 1.92, NAVY)
tb(s, 0.80, 5.12, 11.8, 0.38, "รายการอ้างอิง (โค้ด, ข้อมูล และงานวิชาการ)", 14.5, True, NAVY)
tb(s, 0.80, 5.50, 11.8, 1.42, [
    "• โค้ดและเอกสารในโครงงาน: run_sati_cv.py, run_sati_extra.py, dataset/clean_and_verify_dataset.py, SATI_5fold_code_deep_dive.md",
    "• ชุดข้อมูลและผลรันจริง: dataset/sati_dataset_ml_ready_v2.csv (v2.0), cv_results_full/, cv_results_extra/ | Proposal SATI หัวข้อ 1.4.2.5",
    "• อ้างอิงเชิงวิชาการและไลบรารี: Kapoor & Narayanan (2023) Patterns 4(9) [Data Leakage] | scikit-learn StratifiedGroupKFold |",
    "  Platt (1999) [Probability Calibration] | Cohen (1960) & Landis & Koch (1977) [Cohen's κ] | PyThaiNLP (newmm) | XGBoost",
], 12.0, False, NAVY)
tb(s, 11.7, 7.05, 1.1, 0.32, "10 / 10", 10.5, True, GREY, PP_ALIGN.RIGHT)

out_pptx = HERE / "SATI_5fold_deep_dive.pptx"
prs.save(out_pptx)
print("saved:", out_pptx.name)
