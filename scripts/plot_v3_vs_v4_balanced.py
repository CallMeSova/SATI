#!/usr/bin/env python3
"""Generate publication-quality PNG comparison charts: SATI v3 (50/50) vs v4 (50/50).

Reads directly from:
  - results/ver3/{cv_5fold, cv_3seeds_extra}/
  - results/ver4/{cv_5fold, cv_3seeds_extra}/
Outputs 5 high-DPI PNG charts to:
  - results/ver4/charts/
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "ver4" / "charts"
OUT.mkdir(exist_ok=True, parents=True)

CV3 = ROOT / "results" / "ver3" / "cv_5fold"
EX3 = ROOT / "results" / "ver3" / "cv_3seeds_extra"
CV4 = ROOT / "results" / "ver4" / "cv_5fold"
EX4 = ROOT / "results" / "ver4" / "cv_3seeds_extra"

cv3 = pd.read_csv(CV3 / "cv_summary.csv")
cv4 = pd.read_csv(CV4 / "cv_summary.csv")
ho3 = pd.read_csv(CV3 / "holdout_test_results.csv")
ho4 = pd.read_csv(CV4 / "holdout_test_results.csv")
ex3 = pd.read_csv(EX3 / "summary_real_only.csv")
ex4 = pd.read_csv(EX4 / "summary_real_only.csv")
src3 = pd.read_csv(EX3 / "per_source.csv")
src4 = pd.read_csv(EX4 / "per_source.csv")
cal3 = pd.read_csv(EX3 / "calibration_bins.csv")
cal4 = pd.read_csv(EX4 / "calibration_bins.csv")
risk3 = pd.read_csv(EX3 / "risk_levels.csv")
risk4 = pd.read_csv(EX4 / "risk_levels.csv")

# SATI visual palette
NAVY = "#0F172A"
SLATE = "#475569"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
V3_COL = "#64748B"   # Cool slate for ver.3 (baseline 50/50)
V4_COL = "#0D9488"   # Vibrant teal for ver.4 (new 50/50)
BLUE = "#2563EB"
GREEN = "#16A34A"
AMBER = "#D97706"
RED = "#DC2626"

MODELS_ORDER = [
    "Linear SVM",
    "Logistic Regression",
    "Random Forest",
    "Multinomial NB",
    "XGBoost",
]
MODEL_SHORT = {
    "Linear SVM": "Linear\nSVM",
    "Logistic Regression": "Logistic\nReg.",
    "Random Forest": "Random\nForest",
    "Multinomial NB": "Multinomial\nNB",
    "XGBoost": "XGBoost",
}

plt.rcParams.update({
    "font.family": "Tahoma",
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": BORDER,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "font.size": 10.5,
})


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Chart 1: Dataset Composition & Splits (v3 vs v4, both exact 50/50)
# ---------------------------------------------------------------------------
def plot_dataset_size():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor("white")

    # Left: Real vs Augmented stacked
    labels = ["ver.3 (50/50)\nรวม 2,046 แถว", "ver.4 (50/50)\nรวม 2,196 แถว"]
    real_vals = np.array([1340, 1584])
    aug_vals = np.array([706, 612])
    x = np.arange(len(labels))

    b1 = ax1.bar(x, real_vals, width=0.52, color=V4_COL, label="ข้อมูลจริง (Real SMS 100%)")
    b2 = ax1.bar(x, aug_vals, width=0.52, bottom=real_vals, color="#94A3B8", label="ข้อมูลสังเคราะห์ (Augmented, เฉพาะ train)")

    for i in range(2):
        pct_r = real_vals[i] / (real_vals[i] + aug_vals[i]) * 100
        pct_a = aug_vals[i] / (real_vals[i] + aug_vals[i]) * 100
        ax1.text(x[i], real_vals[i] / 2, f"{real_vals[i]:,}\n({pct_r:.1f}%)",
                 ha="center", va="center", color="white", fontweight="bold", fontsize=10.5)
        ax1.text(x[i], real_vals[i] + aug_vals[i] / 2, f"{aug_vals[i]:,}\n({pct_a:.1f}%)",
                 ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        tot = real_vals[i] + aug_vals[i]
        delta_txt = "  (+150 รวม / +244 Real!)" if i == 1 else ""
        ax1.text(x[i], tot + 45, f"{tot:,}{delta_txt}", ha="center", va="bottom",
                 color=NAVY if i == 0 else V4_COL, fontweight="bold", fontsize=9.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 2650)
    ax1.set_ylabel("จำนวนข้อความ (แถว)", color=SLATE, fontweight="bold")
    ax1.set_title("สัดส่วนข้อมูลจริง vs ข้อมูลสังเคราะห์", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax1.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor=BORDER, fontsize=9.2)
    ax1.xaxis.grid(False)

    # Right: Split breakdown (Train / Val / Test)
    splits = ["Total\n(50/50)", "Real-only\n(50/50)", "Train\n(50/50)", "Val\n(100% Real)", "Test\n(100% Real)"]
    v3_sp = [2046, 1340, 1578, 200, 268]
    v4_sp = [2196, 1584, 1642, 238, 316]
    xs = np.arange(len(splits))
    w = 0.36

    r3 = ax2.bar(xs - w / 2, v3_sp, w, color=V3_COL, label="ver.3 (50/50)")
    r4 = ax2.bar(xs + w / 2, v4_sp, w, color=V4_COL, label="ver.4 (50/50)")

    for i in range(len(splits)):
        diff = v4_sp[i] - v3_sp[i]
        ax2.text(xs[i] - w / 2, v3_sp[i] + 35, f"{v3_sp[i]:,}", ha="center", va="bottom", fontsize=8.8, color=SLATE)
        ax2.text(xs[i] + w / 2, v4_sp[i] + 35, f"{v4_sp[i]:,}\n(+{diff})",
                 ha="center", va="bottom", fontsize=8.6, color=V4_COL, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(splits, fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 2650)
    ax2.set_ylabel("จำนวนข้อความ (แถว)", color=SLATE, fontweight="bold")
    ax2.set_title("เปรียบเทียบจำนวนแถวในแต่ละ Split (Zero Leakage)", fontsize=12, fontweight="bold", color=NAVY, pad=12)
    ax2.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor=BORDER, fontsize=9.5)
    ax2.xaxis.grid(False)

    fig.suptitle("เปรียบเทียบโครงสร้างชุดข้อมูล Balanced 50/50: ver.3 vs ver.4",
                 fontsize=14, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    save(fig, "01_dataset_size_v3_vs_v4.png")


# ---------------------------------------------------------------------------
# Chart 2: 5-Fold Stratified Group CV F1 ± SD — Combined ONLY (real_only)
# ---------------------------------------------------------------------------
def plot_cv5fold_f1():
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    order = ["XGBoost", "Linear SVM", "Multinomial NB", "Random Forest", "Logistic Regression"]
    x = np.arange(len(order))
    w = 0.36

    s3 = cv3[(cv3.scope == "real_only") & (cv3.feat_set == "combined")].set_index("model")
    s4 = cv4[(cv4.scope == "real_only") & (cv4.feat_set == "combined")].set_index("model")
    m3 = [s3.loc[m, "f1_mean"] * 100 for m in order]
    e3 = [s3.loc[m, "f1_std"] * 100 for m in order]
    m4 = [s4.loc[m, "f1_mean"] * 100 for m in order]
    e4 = [s4.loc[m, "f1_std"] * 100 for m in order]

    ax.bar(x - w / 2, m3, w, yerr=e3, capsize=4, color=V3_COL, label="ver.3 (50/50, N_real=1,340)",
           error_kw={"ecolor": "#334155", "lw": 1.2})
    ax.bar(x + w / 2, m4, w, yerr=e4, capsize=4, color=V4_COL, label="ver.4 (50/50, N_real=1,584)",
           error_kw={"ecolor": "#115E59", "lw": 1.2})

    for i in range(len(order)):
        diff = m4[i] - m3[i]
        top_y = max(m3[i] + e3[i], m4[i] + e4[i]) + 0.35
        ax.text(x[i], top_y, f"{diff:+.2f}%", ha="center", va="bottom",
                fontsize=9.8, fontweight="bold", color=GREEN if diff >= 0 else RED)
        ax.text(x[i] - w / 2, min(m3[i] - e3[i] - 0.35, m3[i] - 1.1), f"{m3[i]:.2f}%",
                ha="center", va="top", fontsize=8.5, color="white", fontweight="bold")
        ax.text(x[i] + w / 2, min(m4[i] - e4[i] - 0.35, m4[i] - 1.1), f"{m4[i]:.2f}%",
                ha="center", va="top", fontsize=8.5, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("Logistic Regression", "Logistic Reg.") for m in order],
                       fontsize=10.2, fontweight="bold", color=NAVY)
    ax.set_ylim(86, 98.0)
    ax.set_ylabel("F1-Score (%, Mean ± SD)", fontweight="bold", color=SLATE)
    ax.set_title("5-Fold Stratified Group CV — Combined (TF-IDF + 25 HF): ver.4 ชนะครบ 5/5 โมเดล!",
                 fontsize=12.8, fontweight="bold", color=NAVY, pad=14)
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor=BORDER, fontsize=9.8)
    ax.xaxis.grid(False)

    fig.tight_layout()
    save(fig, "02_cv5fold_f1_v3_vs_v4.png")


# ---------------------------------------------------------------------------
# Chart 3: 3 Seeds × 5 Folds — Combined ONLY (F1, ROC-AUC, Brier Score)
# ---------------------------------------------------------------------------
def plot_3seeds_metrics():
    order = ["XGBoost", "Random Forest", "Multinomial NB", "Linear SVM", "Logistic Regression"]
    short = [m.replace("Logistic Regression", "Logistic Reg.") for m in order]
    s3 = ex3[ex3.feat == "both"].set_index("model")
    s4 = ex4[ex4.feat == "both"].set_index("model")

    f1_3 = [s3.loc[m, "f1_mean"] * 100 for m in order]
    f1_4 = [s4.loc[m, "f1_mean"] * 100 for m in order]
    auc_3 = [s3.loc[m, "auc_mean"] for m in order]
    auc_4 = [s4.loc[m, "auc_mean"] for m in order]
    br_3 = [s3.loc[m, "brier_mean"] for m in order]
    br_4 = [s4.loc[m, "brier_mean"] for m in order]

    y = np.arange(len(order))[::-1]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.4), sharey=True)

    # Panel 1: F1
    for i in range(len(order)):
        ax1.plot([f1_3[i], f1_4[i]], [y[i], y[i]], color=GREEN, lw=2.8, alpha=0.85)
    ax1.scatter(f1_3, y, color=V3_COL, s=85, zorder=4, label="ver.3 (50/50)")
    ax1.scatter(f1_4, y, color=V4_COL, s=95, zorder=5, label="ver.4 (50/50)")
    for i in range(len(order)):
        ax1.text(f1_3[i] - 0.14, y[i], f"{f1_3[i]:.2f}", va="center", ha="right", fontsize=8.3, color=SLATE)
        ax1.text(f1_4[i] + 0.14, y[i], f"{f1_4[i]:.2f} ({f1_4[i]-f1_3[i]:+.2f}%)", va="center", ha="left",
                 fontsize=8.4, color=GREEN, fontweight="bold")
    ax1.set_xlim(90.0, 96.3)
    ax1.set_xlabel("F1-Score (%) — สูงกว่าดีกว่า", fontweight="bold", color=SLATE)
    ax1.set_title("F1-Score (ชนะ 5/5!)", fontweight="bold", color=NAVY, pad=10)

    # Panel 2: ROC-AUC
    for i in range(len(order)):
        ax2.plot([auc_3[i], auc_4[i]], [y[i], y[i]], color=GREEN, lw=2.8, alpha=0.85)
    ax2.scatter(auc_3, y, color=V3_COL, s=85, zorder=4)
    ax2.scatter(auc_4, y, color=V4_COL, s=95, zorder=5)
    for i in range(len(order)):
        ax2.text(auc_3[i] - 0.0006, y[i], f"{auc_3[i]:.4f}", va="center", ha="right", fontsize=8.1, color=SLATE)
        ax2.text(auc_4[i] + 0.0006, y[i], f"{auc_4[i]:.4f} ({auc_4[i]-auc_3[i]:+.4f})", va="center", ha="left",
                 fontsize=8.2, color=GREEN, fontweight="bold")
    ax2.set_xlim(0.968, 0.992)
    ax2.set_xlabel("ROC-AUC — สูงกว่าดีกว่า", fontweight="bold", color=SLATE)
    ax2.set_title("ROC-AUC (ชนะ 5/5!)", fontweight="bold", color=NAVY, pad=10)

    # Panel 3: Brier Score (lower is better!)
    for i in range(len(order)):
        ax3.plot([br_3[i], br_4[i]], [y[i], y[i]], color=GREEN, lw=2.8, alpha=0.85)
    ax3.scatter(br_3, y, color=V3_COL, s=85, zorder=4, label="ver.3 (50/50)")
    ax3.scatter(br_4, y, color=V4_COL, s=95, zorder=5, label="ver.4 (50/50)")
    for i in range(len(order)):
        ax3.text(br_3[i] + 0.0008, y[i], f"{br_3[i]:.4f}", va="center", ha="left", fontsize=8.1, color=SLATE)
        ax3.text(br_4[i] - 0.0008, y[i], f"{br_4[i]:.4f} ({br_4[i]-br_3[i]:+.4f})", va="center", ha="right",
                 fontsize=8.2, color=GREEN, fontweight="bold")
    ax3.set_xlim(0.033, 0.071)
    ax3.set_xlabel("Brier Score — ต่ำกว่าดีกว่า (ซ้ายดีกว่า)", fontweight="bold", color=SLATE)
    ax3.set_title("Brier Score (ดีขึ้น 5/5!)", fontweight="bold", color=NAVY, pad=10)

    ax1.set_yticks(y)
    ax1.set_yticklabels(short, fontsize=10.2, fontweight="bold", color=NAVY)
    ax3.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor=BORDER, fontsize=9.2)

    fig.suptitle("3 Seeds × 5 Folds — Combined (TF-IDF + 25 HF): ver.3 vs ver.4 (ดีขึ้นครบ 5/5 ทุกตัวชี้วัด!)",
                 fontsize=13.0, fontweight="bold", color=NAVY, y=1.03)
    fig.tight_layout()
    save(fig, "03_3seeds_f1_auc_brier_v3_vs_v4.png")


# ---------------------------------------------------------------------------
# Chart 4: Hold-out Test F1 Comparison & Delta — Combined ONLY
# ---------------------------------------------------------------------------
def plot_holdout_delta():
    order = ["Linear SVM", "Random Forest", "XGBoost", "Multinomial NB", "Logistic Regression"]
    short = [m.replace("Logistic Regression", "Logistic Reg.") for m in order]
    s3 = ho3[ho3.feat_set == "combined"].set_index("model")
    s4 = ho4[ho4.feat_set == "combined"].set_index("model")

    v3_f1 = [s3.loc[m, "f1"] * 100 for m in order]
    v4_f1 = [s4.loc[m, "f1"] * 100 for m in order]
    deltas = [b - a for a, b in zip(v3_f1, v4_f1)]

    y = np.arange(len(order))[::-1]
    h = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4), sharey=True, gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax1.barh(y + h / 2, v3_f1, h, color=V3_COL, label="ver.3 Hold-out (N=268, 134:134)")
    ax1.barh(y - h / 2, v4_f1, h, color=V4_COL, label="ver.4 Hold-out (N=316, 158:158)")
    for i in range(len(order)):
        m = order[i]
        fp3, fn3 = int(s3.loc[m, "FP"]), int(s3.loc[m, "FN"])
        fp4, fn4 = int(s4.loc[m, "FP"]), int(s4.loc[m, "FN"])
        ax1.text(v3_f1[i] + 0.18, y[i] + h / 2, f"{v3_f1[i]:.2f}%  (FP {fp3}/FN {fn3})",
                 va="center", fontsize=8.3, color=SLATE)
        ax1.text(v4_f1[i] + 0.18, y[i] - h / 2, f"{v4_f1[i]:.2f}%  (FP {fp4}/FN {fn4})",
                 va="center", fontsize=8.3, color=V4_COL, fontweight="bold")
    ax1.set_xlim(84, 99.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(short, fontsize=10.2, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Hold-out Test F1-Score (%)", fontweight="bold", color=SLATE)
    ax1.set_title("F1-Score บนชุด Test จริง (Combined, ก่อนจูน)", fontweight="bold", color=NAVY, pad=26)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor=BORDER, fontsize=8.8)
    ax1.yaxis.grid(False)

    bar_cols = [GREEN if d >= 0 else RED for d in deltas]
    ax2.barh(y, deltas, height=0.56, color=bar_cols, alpha=0.88)
    ax2.axvline(0, color=NAVY, lw=1.0)
    for i, d in enumerate(deltas):
        ha = "left" if d >= 0 else "right"
        pad = 0.12 if d >= 0 else -0.12
        ax2.text(d + pad, y[i], f"{d:+.2f}%", va="center", ha=ha, fontsize=9.2,
                 fontweight="bold", color=GREEN if d >= 0 else RED)
    ax2.set_xlim(-1.8, 4.6)
    ax2.set_xlabel("ส่วนต่าง Δ F1 (ver.4 − ver.3, จุดเปอร์เซ็นต์)", fontweight="bold", color=SLATE)
    ax2.set_title("การเปลี่ยนแปลง Δ F1 (ชนะ 4/5 โมเดล)", fontweight="bold", color=NAVY, pad=26)
    ax2.yaxis.grid(False)

    fig.suptitle("Hold-out Test จริง (100% Real, 50/50) — Combined (TF-IDF + 25 HF): ver.3 vs ver.4",
                 fontsize=13.0, fontweight="bold", color=NAVY, y=1.03)
    fig.tight_layout()
    save(fig, "04_holdout_and_delta_v3_vs_v4.png")


# ---------------------------------------------------------------------------
# Chart 5: Per-Source Accuracy, Calibration Curve & 3-Color Risk Bands
# ---------------------------------------------------------------------------
def plot_source_cal_risk():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # Panel 1: Per-source accuracy (3-seed OOF best combined XGBoost)
    sources = ["public_github", "real_ocr", "research_curated", "real_sms_export"]
    src_labels = ["public_github\n(775 → 795)", "real_ocr\n(229 → 279)", "research_curated\n(336 → 428)", "real_sms_export\n(ใหม่: 82)"]
    s3_map = dict(zip(src3.source_type, src3.acc * 100))
    s4_map = dict(zip(src4.source_type, src4.acc * 100))

    x = np.arange(len(sources))
    w = 0.36
    vals3 = [s3_map.get(s, np.nan) for s in sources]
    vals4 = [s4_map.get(s, np.nan) for s in sources]

    for i in range(len(sources)):
        if not np.isnan(vals3[i]):
            ax1.bar(x[i] - w / 2, vals3[i], w, color=V3_COL, label="ver.3" if i == 0 else "")
            ax1.text(x[i] - w / 2, vals3[i] + 0.25, f"{vals3[i]:.2f}%", ha="center", va="bottom", fontsize=7.8, color=SLATE)
        ax1.bar(x[i] + (w / 2 if not np.isnan(vals3[i]) else 0), vals4[i], w, color=V4_COL, label="ver.4" if i == 0 else "")
        ax1.text(x[i] + (w / 2 if not np.isnan(vals3[i]) else 0), vals4[i] + 0.25, f"{vals4[i]:.2f}%",
                 ha="center", va="bottom", fontsize=7.8, color=V4_COL, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(src_labels, fontsize=8.3, color=NAVY)
    ax1.set_ylim(88, 100)
    ax1.set_ylabel("Accuracy (%)", fontweight="bold", color=SLATE)
    ax1.set_title("ความแม่นยำรายแหล่งข้อมูล\n(XGBoost Combined, 3-Seed)", fontsize=10.8, fontweight="bold", color=NAVY)
    ax1.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor=BORDER, fontsize=8.8)
    ax1.xaxis.grid(False)

    # Panel 2: Calibration curve
    mids = np.arange(0.05, 1.0, 0.1)
    ax2.plot([0, 1], [0, 1], ls="--", color="#94A3B8", lw=1.4, label="Ideal Calibration (y = x)")
    ax2.plot(mids, cal3["mean"].values, marker="o", lw=2.0, color=V3_COL, label="ver.3 (Brier 0.0520)")
    ax2.plot(mids, cal4["mean"].values, marker="s", lw=2.3, color=V4_COL, label="ver.4 (Brier 0.0480)")
    ax2.set_xlabel("ค่าความน่าจะเป็นที่ทำนาย P(Scam)", fontweight="bold", color=SLATE)
    ax2.set_ylabel("สัดส่วน Scam จริงในแต่ละช่วง", fontweight="bold", color=SLATE)
    ax2.set_title("Reliability / Calibration Curve\n(XGBoost Combined, 3-Seed OOF)", fontsize=10.8, fontweight="bold", color=NAVY)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor=BORDER, fontsize=8.5)

    # Panel 3: 3-Color Risk Bands (<0.20 / 0.20–0.80 / >=0.80)
    r3 = risk3[(risk3.green_below == 0.2) & (risk3.red_from == 0.8)].iloc[0]
    r4 = risk4[(risk4.green_below == 0.2) & (risk4.red_from == 0.8)].iloc[0]
    zones = ["โซนเขียว\n(< 20%)\nยิ่งต่ำยิ่งดี", "โซนเหลือง\n(20%–80%)\nก้ำกึ่ง ~50%", "โซนแดง\n(≥ 80%)\nยิ่งสูงยิ่งดี"]
    z3 = [r3.green_scam_pct, r3.yellow_scam_pct, r3.red_scam_pct]
    z4 = [r4.green_scam_pct, r4.yellow_scam_pct, r4.red_scam_pct]
    n3 = [int(r3.green_n), int(r3.yellow_n), int(r3.red_n)]
    n4 = [int(r4.green_n), int(r4.yellow_n), int(r4.red_n)]

    xz = np.arange(3)
    zone_cols_v4 = [GREEN, AMBER, RED]
    ax3.bar(xz - w / 2, z3, w, color=V3_COL, alpha=0.82, label="ver.3 (N=1,340)")
    ax3.bar(xz + w / 2, z4, w, color=zone_cols_v4, label="ver.4 (N=1,584)")
    for i in range(3):
        ax3.text(xz[i] - w / 2, z3[i] + 1.8, f"{z3[i]:.1f}%\n(n={n3[i]})", ha="center", va="bottom", fontsize=7.6, color=SLATE)
        ax3.text(xz[i] + w / 2, z4[i] + 1.8, f"{z4[i]:.1f}%\n(n={n4[i]})", ha="center", va="bottom", fontsize=7.8,
                 color=zone_cols_v4[i], fontweight="bold")
    ax3.set_xticks(xz)
    ax3.set_xticklabels(zones, fontsize=8.7, fontweight="bold", color=NAVY)
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("สัดส่วนข้อความ Scam จริง (%)", fontweight="bold", color=SLATE)
    ax3.set_title("เกณฑ์ความเสี่ยง 3 สี (0.20 / 0.80)\n(เขียวหลุดน้อยลง / แดงแม่นขึ้น)", fontsize=10.8, fontweight="bold", color=NAVY)
    ax3.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor=BORDER, fontsize=8.5)
    ax3.xaxis.grid(False)

    fig.suptitle("วิเคราะห์เชิงลึก: รายแหล่งข้อมูล, Calibration และเกณฑ์ความเสี่ยง 3 สี (ver.3 vs ver.4)",
                 fontsize=13.2, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    save(fig, "05_source_calibration_risk_v3_vs_v4.png")


if __name__ == "__main__":
    plot_dataset_size()
    plot_cv5fold_f1()
    plot_3seeds_metrics()
    plot_holdout_delta()
    plot_source_cal_risk()
    print(f"\nAll 5 charts generated successfully in: {OUT}")
