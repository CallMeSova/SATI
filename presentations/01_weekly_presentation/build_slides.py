#!/usr/bin/env python3
"""สร้างกราฟ (charts/*.png) และสไลด์ SATI_weekly_slides.pptx จากผลที่รันจริง
รัน:  python build_slides.py   (ต้องมี matplotlib, python-pptx, pandas)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CH = HERE / "charts"; CH.mkdir(exist_ok=True)
EX = ROOT / "results/ver2/cv_3seeds_extra"
V1 = ROOT / "results/ver1"

NAVY, BLUE, RED, GREEN, GREY, AMBER, LIGHT = "#1F2A44", "#3E63DD", "#E5484D", "#30A46C", "#9AA3B2", "#F5A524", "#F4F6FA"
plt.rcParams.update({"font.family": "Tahoma", "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 15, "axes.edgecolor": "#B8C0CC"})
W, H = 12.5, 5.6


def save(fig, name):
    fig.savefig(CH / name, dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)


# ---------- 1) composition: ก่อน vs หลัง ----------
fig, ax = plt.subplots(figsize=(W, H))
labels = ["ก่อน (v1)\n5,192 แถว", "หลัง (v2.0)\n2,219 แถว"]
real = [1453, 1453]; aug = [3739, 766]
ax.barh(labels, real, color=GREEN, label="ข้อมูลจริงที่มีที่มา")
ax.barh(labels, aug, left=real, color=RED, alpha=.85, label="ข้อมูลสังเคราะห์ (ไม่มีแหล่งอ้างอิง)")
for i, (r, a) in enumerate(zip(real, aug)):
    ax.text(r / 2, i, f"จริง {r:,}\n({r/(r+a):.0%})", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
    ax.text(r + a / 2, i, f"สังเคราะห์ {a:,}\n({a/(r+a):.0%})", ha="center", va="center", color="white", fontsize=16, fontweight="bold")
ax.invert_yaxis(); ax.set_xlabel("จำนวนแถว"); ax.legend(loc="lower right", frameon=False, fontsize=13)
save(fig, "01_composition.png")

# ---------- 2) waterfall 5,192 -> 2,219 ----------
fig, ax = plt.subplots(figsize=(W, H))
steps = [("v1", 5192, None), ("ตัดสังเคราะห์ที่รั่วเข้า\nกลุ่มของ val/test", -600, None),
         ("จำกัดสังเคราะห์\n≤5 แถว/กลุ่ม", -2373, None), ("v2.0", 2219, None)]
cur = 0; xs = range(len(steps))
for i, (n, v, _) in enumerate(steps):
    if i in (0, 3):
        ax.bar(i, v, color=BLUE if i == 0 else GREEN); ax.text(i, v + 80, f"{v:,}", ha="center", fontsize=17, fontweight="bold"); cur = v
    else:
        ax.bar(i, v, bottom=cur, color=RED); ax.text(i, cur + 80, f"{v:,}", ha="center", fontsize=17, fontweight="bold", color=RED); cur += v
ax.set_xticks(list(xs)); ax.set_xticklabels([s[0] for s in steps], fontsize=14); ax.set_ylabel("จำนวนแถว"); ax.set_ylim(0, 6000)
save(fig, "02_waterfall.png")

# ---------- 3) leakage + inflated performance ----------
fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1, 1.4]})
ax = axs[0]
ax.bar(["แบ่งด้วย\ntemplate_id (เดิม)", "แบ่งด้วย\ngroup_id (ใหม่)"], [19.1, 0], color=[RED, GREEN])
ax.text(0, 19.8, "19.1%", ha="center", fontsize=20, fontweight="bold", color=RED); ax.text(1, .8, "0%", ha="center", fontsize=20, fontweight="bold", color=GREEN)
ax.set_ylabel("% ของแถว test ที่มีข้อความ\nเกือบเหมือนกันใน train"); ax.set_ylim(0, 24)
ax = axs[1]
names = ["เล่มเดิม\n(ไม่กัน leakage)", "ข้อมูลจริงล้วน\nแบ่งตามกลุ่ม", "v2.0 5-Fold\n(รอบเต็ม)"]
vals = [97.5, 94.4, 95.7]; ax.bar(names, vals, color=[RED, BLUE, GREEN]); ax.set_ylim(80, 100)
for i, v in enumerate(vals): ax.text(i, v + .3, f"{v}%", ha="center", fontsize=18, fontweight="bold")
ax.set_ylabel("F1 (%)")
fig.tight_layout(); save(fig, "03_leakage.png")

# ---------- 4) split before/after ----------
fig, axs = plt.subplots(1, 2, figsize=(W, H), sharey=True)
ax = axs[0]
ax.bar(["ทั้งชุด\n(ไม่มี split)"], [1453], color=GREEN); ax.bar(["ทั้งชุด\n(ไม่มี split)"], [3739], bottom=[1453], color=RED)
ax.set_title("ก่อน: ไม่มีชุด val/test ที่แยกชัด\nสังเคราะห์ปนทุกส่วน", fontsize=15); ax.set_ylabel("จำนวนแถว")
ax = axs[1]
sp = ["train", "val", "test"]; r = [945, 217, 291]; a = [766, 0, 0]
ax.bar(sp, r, color=GREEN, label="จริง"); ax.bar(sp, a, bottom=r, color=RED, label="สังเคราะห์")
for i, (x, y) in enumerate(zip(r, a)):
    ax.text(i, x / 2, f"{x:,}", ha="center", color="white", fontsize=16, fontweight="bold")
    if y: ax.text(i, x + y / 2, f"{y:,}", ha="center", color="white", fontsize=16, fontweight="bold")
ax.set_title("หลัง: val/test เป็นข้อมูลจริง 100%\nสังเคราะห์อยู่ใน train เท่านั้น", fontsize=15); ax.legend(frameon=False)
fig.tight_layout(); save(fig, "04_split.png")

# ---------- 5) PII / shortcut before-after ----------
fig, ax = plt.subplots(figsize=(W, H))
items = ["เบอร์โทรดิบใน text", "LINE ID ใน text_masked", "<#> / autofill\nท้ายข้อความ", "label ผิด\n(ต้องแก้)"]
before = [379, 103, 67, 40]; after = [0, 0, 0, 0]
x = np.arange(len(items)); ax.bar(x - .18, before, .36, color=RED, label="ก่อน"); ax.bar(x + .18, after, .36, color=GREEN, label="หลัง")
for i, v in enumerate(before): ax.text(i - .18, v + 6, f"{v}", ha="center", fontsize=16, fontweight="bold", color=RED)
for i in range(len(items)): ax.text(i + .18, 6, "0", ha="center", fontsize=16, fontweight="bold", color=GREEN)
ax.set_xticks(x); ax.set_xticklabels(items, fontsize=14); ax.set_ylabel("จำนวนแถว"); ax.legend(frameon=False)
save(fig, "05_pii_shortcut.png")

# ---------- 6) 5-fold diagram ----------
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
for f in range(5):
    y = 5 - f
    ax.text(.1, y + .2, f"Fold {f+1}", fontsize=15, va="center", fontweight="bold")
    for k in range(5):
        c = RED if k == f else BLUE
        ax.add_patch(FancyBboxPatch((1.4 + k * 1.5, y - .05), 1.4, .5, boxstyle="round,pad=0.02", fc=c, ec="none", alpha=.9))
        ax.text(2.1 + k * 1.5, y + .2, "TEST" if k == f else "TRAIN", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
ax.text(5, .15, "ทุกแถวที่อยู่ group_id เดียวกันจะอยู่ในส่วนเดียวกันเสมอ (ไม่ข้ามระหว่าง TRAIN/TEST)  |  TF-IDF fit ใหม่เฉพาะส่วน TRAIN ของแต่ละรอบ",
        ha="center", fontsize=13, color=NAVY)
save(fig, "06_fold.png")

# ---------- 7) Context vs Content vs Both ----------
s = pd.read_csv(EX / "summary_real_only.csv")
piv = s.pivot(index="model", columns="feat", values="f1_mean") * 100
order = ["Logistic Regression", "Linear SVM", "Multinomial NB", "Random Forest", "XGBoost"]
piv = piv.loc[order]
fig, ax = plt.subplots(figsize=(W, H)); x = np.arange(5); w = .26
for j, (c, col, lab) in enumerate([("context", BLUE, "Context (TF-IDF คำ)"), ("content", GREY, "Content (25 ฟีเจอร์)"), ("both", GREEN, "ต่อเวกเตอร์ (Context+Content)")]):
    bars = ax.bar(x + (j - 1) * w, piv[c], w, color=col, label=lab)
    for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .4, f"{b.get_height():.1f}", ha="center", fontsize=11)
ax.set_xticks(x); ax.set_xticklabels([o.replace(" ", "\n", 1) for o in order], fontsize=13); ax.set_ylim(75, 100); ax.set_ylabel("F1 เฉลี่ย (%)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.12), fontsize=13)
save(fig, "07_context_content.png")

# ---------- 7b) v1 (เก่า) vs v2.0 (ปัจจุบัน) — เน้นต่อเวกเตอร์ ----------
v1 = pd.read_csv(V1 / "v1_summary.csv")
v1_all = v1[(v1.split_mode == "v1_template_group") & (v1.scope == "all")]
p_v1 = v1_all.pivot(index="model", columns="feat", values="f1_mean").loc[order] * 100
p_v2 = piv.loc[order]

fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.45, 1.0]})

# Left: ต่อเวกเตอร์ (Context+Content) 5 โมเดล — v1 vs v2.0
ax = axs[0]
x = np.arange(len(order)); w = 0.36
b1 = ax.bar(x - w / 2, p_v1["both"], w, color=RED, alpha=0.88, label="ข้อมูลเก่า v1 (5,192 แถว, วัดรวมสังเคราะห์ 72%)")
b2 = ax.bar(x + w / 2, p_v2["both"], w, color=GREEN, label="ข้อมูลปัจจุบัน v2.0 (วัดข้อมูลจริง 100%, ไร้รั่ว)")
for i in range(len(order)):
    v_old, v_new = p_v1["both"].iloc[i], p_v2["both"].iloc[i]
    diff = v_new - v_old
    ax.text(x[i] - w / 2, v_old + 0.3, f"{v_old:.1f}", ha="center", va="bottom", fontsize=11, color=RED, fontweight="bold")
    ax.text(x[i] + w / 2, v_new + 0.3, f"{v_new:.1f}", ha="center", va="bottom", fontsize=11, color=GREEN, fontweight="bold")
    ax.text(x[i], max(v_old, v_new) + 1.45, f"{diff:+.1f}%", ha="center", va="bottom", fontsize=11,
            color=NAVY, fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc=LIGHT, ec="#CBD5E1", lw=0.8))
ax.set_xticks(x); ax.set_xticklabels([o.replace(" ", "\n", 1) for o in order], fontsize=12)
ax.set_ylim(82, 101.5); ax.set_ylabel("F1 เฉลี่ย (%)"); ax.set_title("แบบต่อเวกเตอร์ (Context + Content)", fontsize=14, fontweight="bold", pad=10)

# Right: ค่าเฉลี่ย 5 โมเดล แยกตามชุดฟีเจอร์ — v1 vs v2.0
ax = axs[1]
f_keys = ["context", "content", "both"]
f_labs = ["Context\n(TF-IDF)", "Content\n(25 ฟีเจอร์)", "ต่อเวกเตอร์\n(รวมกัน)"]
m_v1 = [p_v1[k].mean() for k in f_keys]
m_v2 = [p_v2[k].mean() for k in f_keys]
x2 = np.arange(3); w2 = 0.36
ax.bar(x2 - w2 / 2, m_v1, w2, color=RED, alpha=0.88)
ax.bar(x2 + w2 / 2, m_v2, w2, color=GREEN)
for i in range(3):
    diff = m_v2[i] - m_v1[i]
    ax.text(x2[i] - w2 / 2, m_v1[i] + 0.3, f"{m_v1[i]:.1f}", ha="center", va="bottom", fontsize=11, color=RED, fontweight="bold")
    ax.text(x2[i] + w2 / 2, m_v2[i] + 0.3, f"{m_v2[i]:.1f}", ha="center", va="bottom", fontsize=11, color=GREEN, fontweight="bold")
    ax.text(x2[i], max(m_v1[i], m_v2[i]) + 1.45, f"{diff:+.1f}%", ha="center", va="bottom", fontsize=11,
            color=NAVY, fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc=LIGHT, ec="#CBD5E1", lw=0.8))
ax.set_xticks(x2); ax.set_xticklabels(f_labs, fontsize=12)
ax.set_ylim(82, 101.5); ax.set_title("ค่าเฉลี่ย 5 โมเดล ตามชุดฟีเจอร์", fontsize=14, fontweight="bold", pad=10)

handles, labels_leg = axs[0].get_legend_handles_labels()
fig.legend(handles, labels_leg, loc="upper center", ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, "07b_v1_vs_v2_concat.png")

# ---------- 8) stability (mean +- sd) best feature set per model ----------
fig, ax = plt.subplots(figsize=(W, H))
rows = []
for m in order:
    sub = s[s.model == m].sort_values("f1_mean", ascending=False).iloc[0]; rows.append((m, sub.feat, sub.f1_mean * 100, sub.f1_std * 100, sub.auc_mean))
rows.sort(key=lambda r: r[2])
ax.barh([f"{r[0]}\n({ {'context':'TF-IDF','content':'25 ฟีเจอร์','both':'ต่อเวกเตอร์'}[r[1]] })" for r in rows], [r[2] for r in rows],
        xerr=[r[3] for r in rows], color=BLUE, capsize=5)
for i, r in enumerate(rows): ax.text(r[2] + r[3] + .15, i, f"{r[2]:.1f} ± {r[3]:.1f}", va="center", fontsize=14, fontweight="bold")
ax.set_xlim(88, 98); ax.set_xlabel("F1 เฉลี่ย ± SD (3 seeds × 5 folds, ข้อมูลจริง)")
save(fig, "08_models.png")

# ---------- 8b) v1 vs v2.0 stability (best feature set per model, mean +- SD) ----------
v1a = v1[(v1.split_mode == "v1_template_group") & (v1.scope == "all")]
rows2 = []
for m in order:
    a = v1a[v1a.model == m].sort_values("f1_mean", ascending=False).iloc[0]
    b = s[s.model == m].sort_values("f1_mean", ascending=False).iloc[0]
    rows2.append((m, a.f1_mean * 100, a.f1_std * 100, b.f1_mean * 100, b.f1_std * 100))
fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axs[0]; x = np.arange(5); w = .36
ax.bar(x - w / 2, [r[1] for r in rows2], w, yerr=[r[2] for r in rows2], capsize=5, color=RED, alpha=.88, label="v1 เก่า (5,192 แถว)")
ax.bar(x + w / 2, [r[3] for r in rows2], w, yerr=[r[4] for r in rows2], capsize=5, color=GREEN, label="v2.0 ปัจจุบัน (จริง 100%)")
for i, r in enumerate(rows2):
    ax.text(x[i] - w / 2, r[1] + r[2] + .25, f"{r[1]:.1f}\n±{r[2]:.1f}", ha="center", fontsize=10.5, color=RED, fontweight="bold")
    ax.text(x[i] + w / 2, r[3] + r[4] + .25, f"{r[3]:.1f}\n±{r[4]:.1f}", ha="center", fontsize=10.5, color=GREEN, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([o.replace(" ", "\n", 1) for o in order], fontsize=12)
ax.set_ylim(88, 100.5); ax.set_ylabel("F1 เฉลี่ย ± SD (%)"); ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.13), fontsize=12)
ax.set_title("คะแนนเฉลี่ย (ชุดฟีเจอร์ที่ดีสุดของแต่ละโมเดล)", fontsize=13, pad=34)
ax = axs[1]
sd1 = [r[2] for r in rows2]; sd2 = [r[4] for r in rows2]
ax.bar(x - w / 2, sd1, w, color=RED, alpha=.88); ax.bar(x + w / 2, sd2, w, color=GREEN)
for i in range(5):
    ax.text(x[i] - w / 2, sd1[i] + .03, f"{sd1[i]:.2f}", ha="center", fontsize=10.5, color=RED, fontweight="bold")
    ax.text(x[i] + w / 2, sd2[i] + .03, f"{sd2[i]:.2f}", ha="center", fontsize=10.5, color=GREEN, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([o.split()[-1] if o != "Logistic Regression" else "LR" for o in order], fontsize=12)
ax.set_ylabel("SD ของ F1 (ยิ่งต่ำ = ยิ่งนิ่ง)"); ax.set_title("ความนิ่งข้าม fold × seed (SD)", fontsize=13, pad=34)
fig.tight_layout(); save(fig, "08b_v1_vs_v2_models.png")

# ---------- 6b) per-fold walkthrough (seed 42, Linear SVM + TF-IDF, real only) ----------
FULL = ROOT / "results/ver2/cv_5fold"
fc = pd.read_csv(FULL / "fold_composition.csv")
pf = pd.read_csv(FULL / "cv_fold_results_tfidf.csv")
pf = pf[(pf.scope == "real_only") & (pf.model == "Linear SVM")].sort_values("fold")
f1s = pf.f1.values * 100; mu, sd = f1s.mean(), f1s.std(ddof=1)
fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axs[0]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 7.2)
hdr = ["Fold", "train", "test", "กลุ่ม (test)", "scam %"]; xs_ = [.4, 2.1, 3.7, 5.5, 8.4]
for xx, hh in zip(xs_, hdr): ax.text(xx, 6.6, hh, fontsize=12.5, fontweight="bold", color=NAVY)
for i, r in fc.iterrows():
    yy = 5.6 - i * .95
    ax.add_patch(FancyBboxPatch((.15, yy - .32), 9.6, .78, boxstyle="round,pad=0.02", fc=LIGHT, ec="none"))
    for xx, vv in zip(xs_, [f"{int(r.fold)}", f"{int(r.train_n):,}", f"{int(r.test_n)}", f"{int(r.test_groups)}", f"{r.test_scam_pct:.1f}"]):
        ax.text(xx, yy + .06, vv, fontsize=13)
ax.text(.4, .35, "แต่ละ fold ขนาดใกล้เคียงกัน และสัดส่วน scam เท่ากัน (55.4–55.6%)", fontsize=11.5, color=NAVY)
ax = axs[1]
cols = [RED if v == f1s.min() else BLUE for v in f1s]
ax.axhspan(mu - sd, mu + sd, color=GREEN, alpha=.15, label=f"ช่วง ±1 SD ({sd:.2f})")
ax.axhline(mu, color=GREEN, lw=2.5, label=f"ค่าเฉลี่ย {mu:.2f}%")
bars = ax.bar([f"Fold {i}" for i in pf.fold], f1s, color=cols, width=.6)
for b, v in zip(bars, f1s): ax.text(b.get_x() + b.get_width() / 2, v + .15, f"{v:.2f}", ha="center", fontsize=13, fontweight="bold")
ax.set_ylim(90, 100.2); ax.set_ylabel("F1 บนข้อมูลจริงใน test fold (%)")
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=11.5)
ax.set_title("ตัวอย่าง: Linear SVM + TF-IDF (seed 42)", fontsize=13)
fig.tight_layout(); save(fig, "06b_fold_results.png")

# ---------- 9) calibration ----------
cal = pd.read_csv(EX / "calibration_bins.csv")
mid = np.arange(0.05, 1.0, 0.1)
fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axs[0]; ax.plot([0, 1], [0, 1], "--", color=GREY, label="เส้นอุดมคติ"); ax.plot(mid, cal["mean"], "o-", color=BLUE, lw=3, ms=9, label="ผลจริง")
ax.set_xlabel("ความน่าจะเป็นที่โมเดลให้ (P scam)"); ax.set_ylabel("สัดส่วน scam จริง"); ax.legend(frameon=False)
ax = axs[1]; zones = ["เขียว\n<0.3", "เหลือง\n0.3–0.7", "แดง\n≥0.7"]; v = [3.7, 50.0, 95.5]; n = [629, 60, 764]
ax.bar(zones, v, color=[GREEN, AMBER, RED])
for i, (a, b) in enumerate(zip(v, n)): ax.text(i, a + 2, f"{a}%\n(n={b})", ha="center", fontsize=14, fontweight="bold")
ax.set_ylim(0, 115); ax.set_ylabel("% scam จริงในแต่ละโซน")
fig.tight_layout(); save(fig, "09_calibration.png")

# ---------- 10) readiness scorecard ----------
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 8)
checks = [("ไม่มี leakage ข้ามชุด (0 กลุ่ม)", 1), ("val/test เป็นข้อมูลจริง 100%", 1), ("ไม่มีข้อมูลส่วนบุคคลหลุด", 1), ("ผลนิ่ง SD ≈ 1–2% ทุกโมเดล", 1),
          ("CV สอดคล้อง hold-out (95% vs 93–94%)", 1), ("Label ยืนยันโดยคนที่ 2 (Cohen's κ)", 0), ("เก็บ Normal จริงที่มีลิงก์เพิ่ม", 0), ("วัด OCR error (Typhoon OCR)", 0)]
for i, (t, ok) in enumerate(checks):
    y = 7.3 - i * .95; c = GREEN if ok else AMBER
    ax.add_patch(FancyBboxPatch((.2, y - .3), 9.6, .72, boxstyle="round,pad=0.02", fc=LIGHT, ec="none"))
    ax.add_patch(plt.Circle((.8, y + .06), .27, color=c)); ax.text(.8, y + .04, "OK" if ok else "...", color="white", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(1.4, y + .06, t, va="center", fontsize=17); ax.text(9.6, y + .06, "ผ่านแล้ว" if ok else "ต้องทำต่อ", va="center", ha="right", color=c, fontsize=16, fontweight="bold")
save(fig, "10_readiness.png")

# ---------- 11) confusion matrix + metrics worked example ----------
# ตัวอย่างจริง: out-of-fold, แถวจริง 1,453 แถว, TF-IDF+Handcrafted + Linear SVM (cv_results_full/confusion_matrix_best_real_only.csv)
cm = pd.read_csv(FULL / "confusion_matrix_best_real_only.csv", index_col=0).values
TN, FP, FN, TP = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
acc = (TP + TN) / (TP + TN + FP + FN) * 100; prec = TP / (TP + FP) * 100; rec = TP / (TP + FN) * 100; f1v = 2 * prec * rec / (prec + rec)
fig, axs = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axs[0]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 8)
boxes = [(2.6, 4.2, TN, "TN\nทายถูก: ปกติ", GREEN), (6.0, 4.2, FP, "FP\nปกติถูกทายว่า scam", AMBER),
         (2.6, 1.2, FN, "FN\nscam หลุด", RED), (6.0, 1.2, TP, "TP\nทายถูก: scam", GREEN)]
for x0, y0, v, lab, col in boxes:
    ax.add_patch(FancyBboxPatch((x0, y0), 3.2, 2.7, boxstyle="round,pad=0.03", fc=col, ec="none", alpha=.9))
    ax.text(x0 + 1.6, y0 + 1.75, f"{v:,}", ha="center", va="center", color="white", fontsize=26, fontweight="bold")
    ax.text(x0 + 1.6, y0 + .7, lab, ha="center", va="center", color="white", fontsize=11.5, fontweight="bold")
ax.text(4.6, 7.55, "โมเดลทาย", ha="center", fontsize=14, fontweight="bold", color=NAVY)
ax.text(4.2, 7.0, "ทาย: ปกติ", ha="center", fontsize=12, color=NAVY); ax.text(7.6, 7.0, "ทาย: scam", ha="center", fontsize=12, color=NAVY)
ax.text(.9, 5.5, "จริง:\nปกติ", ha="center", fontsize=12, color=NAVY); ax.text(.9, 2.5, "จริง:\nscam", ha="center", fontsize=12, color=NAVY)
ax = axs[1]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 8)
items = [("Accuracy", f"(TP+TN) / ทั้งหมด", f"({TP}+{TN}) / {TP+TN+FP+FN:,} = {acc:.1f}%", BLUE),
         ("Precision", "TP / (TP+FP)  ทายว่า scam แล้วถูกกี่ %", f"{TP} / ({TP}+{FP}) = {prec:.1f}%", BLUE),
         ("Recall", "TP / (TP+FN)  จับ scam ได้กี่ %", f"{TP} / ({TP}+{FN}) = {rec:.1f}%", BLUE),
         ("F1", "2×P×R / (P+R)  สมดุล P กับ R", f"2×{prec:.1f}×{rec:.1f} / ({prec:.1f}+{rec:.1f}) = {f1v:.1f}%", GREEN)]
for i, (n, fm, ex, col) in enumerate(items):
    y = 6.3 - i * 1.95
    ax.add_patch(FancyBboxPatch((.1, y - .55), 9.8, 1.75, boxstyle="round,pad=0.02", fc=LIGHT, ec="none")); ax.add_patch(FancyBboxPatch((.1, y - .55), .18, 1.75, boxstyle="square,pad=0", fc=col, ec="none"))
    ax.text(.55, y + .85, n, fontsize=16, fontweight="bold", color=col); ax.text(.55, y + .3, fm, fontsize=11.5, color=NAVY)
    ax.text(.55, y - .22, ex, fontsize=13, fontweight="bold", color=NAVY)
fig.tight_layout(); save(fig, "11_metrics_example.png")

# ---------- 12) All Features (Context TF-IDF + 25 Handcrafted Content) ----------
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.4)
# Top banner: Context TF-IDF
ax.add_patch(FancyBboxPatch((0.1, 5.15), 12.8, 1.15, boxstyle="round,pad=0.04", fc="#EEF2FF", ec=BLUE, lw=1.4))
ax.add_patch(FancyBboxPatch((0.1, 5.15), 0.16, 1.15, boxstyle="square,pad=0", fc=BLUE, ec="none"))
ax.text(0.42, 5.95, "1) ฝั่ง Context — TF-IDF คำภาษาไทย (6,858 ฟีเจอร์จริง | เพดาน 20,000 สำหรับ LR/SVM/NB, 3,000 สำหรับ RF/XGB)",
        fontsize=11.3, fontweight="bold", color=BLUE, va="center")
ax.text(0.42, 5.47, "จากคอลัมน์ text_masked → แปลง placeholder (<URL>→tokurl, <PHONE>→tokphone, <OTP>, <LINE_ID>, <ACCOUNT>, <EMAIL>, <NAME>, <NUMBER>)\n→ ตัดคำ PyThaiNLP (newmm) → TF-IDF 1–2 gram (min_df=2, sublinear_tf=True)  *fit ใหม่จาก train ทุก fold*",
        fontsize=9.3, color=NAVY, va="center", linespacing=1.35)

# Bottom 3 columns: 25 Handcrafted Content Features
col_specs = [
    ("2A) โครงสร้าง & สัดส่วน (7 ตัว)", BLUE, 0.1, 4.05, [
        ("hf_01_char_len", "ความยาวข้อความ (ตัวอักษร)"),
        ("hf_02_thai_ratio", "สัดส่วนอักษรภาษาไทย"),
        ("hf_03_digit_count", "จำนวนตัวเลขทั้งหมด"),
        ("hf_04_digit_ratio", "สัดส่วนตัวเลขต่อความยาว"),
        ("hf_05_latin_ratio", "สัดส่วนอักษรภาษาอังกฤษ"),
        ("hf_15_excl_count", "จำนวนเครื่องหมายตกใจ (!)"),
        ("hf_16_quest_count", "จำนวนเครื่องหมายคำถาม (?)"),
    ]),
    ("2B) ช่องทาง & สิ่งต้องสงสัย (9 ตัว)", AMBER, 4.33, 4.15, [
        ("hf_06_url_count", "จำนวน URL (ปกติ+หลบซ่อน)"),
        ("hf_07_has_short_url", "มีลิงก์ย่อ bit.ly/lin.ee (0/1)"),
        ("hf_08_has_obfuscated_url", "มีลิงก์เพี้ยน/เว้นวรรค (0/1)"),
        ("hf_09_has_phone", "มีเบอร์โทรศัพท์ (0/1)"),
        ("hf_10_has_line_id", "มี LINE ID / OA (0/1)"),
        ("hf_11_has_email", "มีอีเมล (0/1)"),
        ("hf_12_has_otp", "มีคำ/รหัส OTP (0/1)"),
        ("hf_13_has_account", "มีเลขบัญชีธนาคาร (0/1)"),
        ("hf_14_has_ussd", "มีรหัสกด *xxx# (0/1)"),
    ]),
    ("2C) คำสำคัญเชิงพฤติกรรม (9 ตัว)", GREEN, 8.66, 4.24, [
        ("hf_17_kw_urgency", "เร่งด่วน (ด่วน, ทันที, รีบ, หมดเขต)"),
        ("hf_18_kw_threat", "ข่มขู่ (ระงับ, อายัด, คดี, กฎหมาย)"),
        ("hf_19_kw_action", "ชวนกด/ทำ (คลิก, แอดไลน์, ยืนยัน)"),
        ("hf_20_kw_money", "การเงิน (บาท, โอน, ยอด, ชำระ)"),
        ("hf_21_kw_reward", "ล่อรางวัล (ฟรี, โบนัส, แจก, คูปอง)"),
        ("hf_22_kw_gambling", "พนัน (สล็อต, บาคาร่า, เครดิตฟรี, ufa)"),
        ("hf_23_kw_loan_job", "กู้/งานเสริม (กู้, สินเชื่อ, ไม่เช็คบูโร)"),
        ("hf_24_kw_bank_gov", "อ้างแบงก์/รัฐ (ธนาคาร, กฟภ, ตำรวจ)"),
        ("hf_25_kw_vas_cred", "ดูดวง/ขอรหัส (บ./ขค, ดูดวง, pin)"),
    ]),
]
for title, col, x0, cw, items in col_specs:
    ax.add_patch(FancyBboxPatch((x0, 0.1), cw, 4.88, boxstyle="round,pad=0.04", fc=LIGHT, ec="#D8E0EC", lw=1.0))
    ax.add_patch(FancyBboxPatch((x0, 4.48), cw, 0.5, boxstyle="round,pad=0.02", fc=col, ec="none"))
    ax.text(x0 + 0.14, 4.73, title, fontsize=10.8, fontweight="bold", color="white", va="center")
    step = 0.46 if len(items) == 9 else 0.56
    start_y = 4.18 if len(items) == 9 else 4.12
    for idx, (fname, desc) in enumerate(items):
        yy = start_y - idx * step
        ax.text(x0 + 0.12, yy, fname, fontsize=8.8, fontweight="bold", color=NAVY, va="center", family="DejaVu Sans Mono")
        ax.text(x0 + 0.12, yy - 0.19, desc, fontsize=8.8, color="#475569", va="center")
save(fig, "12_all_features.png")

# ---------- 13) run_sati_cv.py architecture & methods ----------
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 12.6); ax.set_ylim(0, 6.2)
steps_cv = [
    ("1) โหลด & เตรียมข้อความ", "main() [L131,157] + prep() [L58-61]", BLUE, 0.15, 3.35, 3.85, 2.7, [
        "• อ่าน sati_dataset_ml_ready_v2.csv",
        "• prep(text): แปลง <URL>→tokurl ฯลฯ",
        "  กันตัวตัดคำฉีกแท็ก <...> ขาด",
        "• ดึงรายชื่อคอลัมน์ 25 ฟีเจอร์:",
        "  hf_cols = คอลัมน์ขึ้นต้น 'hf_'",
        "• สร้าง real_mask (แยกข้อมูลจริง)",
    ]),
    ("2) แบ่ง 5-Fold กันรั่ว", "main() [L162-173]", BLUE, 4.35, 3.35, 3.85, 2.7, [
        "• StratifiedGroupKFold(5, seed=42)",
        "  แบ่งตาม group_id (1,407 กลุ่ม)",
        "• assert ตรวจ train ∩ test = 0 กลุ่ม",
        "• บันทึก fold_composition.csv",
        "• เตรียมดัชนี hold-out (split=='train'",
        "  → 'test' ข้อมูลจริง 291 แถว)",
    ]),
    ("3) สกัด & รวมฟีเจอร์ (ต่อ Fold)", "build_features() [L93-111]", GREEN, 8.55, 3.35, 3.9, 2.7, [
        "• make_tfidf() [L68-73] +",
        "  thai_tokenizer() (newmm) [L64-65]",
        "  → fit เฉพาะ tr['text_prep'] เท่านั้น!",
        "• ดึง tr/te[hf_cols] → np.log1p()",
        "  → StandardScaler / MinMax(NB) บน tr",
        "• hstack() ต่อเวกเตอร์ Context+Content",
    ]),
    ("4) ฝึก ทาย และวัดผล", "get_models() [L76-90] + metrics() [L114-116]", AMBER, 0.15, 0.12, 6.0, 2.6, [
        "• get_models(): LR, MultinomialNB, LinearSVC, RandomForest, XGBoost",
        "• ลูป 3 ชุด (tfidf / hf / combined) × 5 โมเดล × 5 fold [L178-190]",
        "• clone(model).fit(Xtr, y[tr]).predict(Xte) → เก็บ oof (out-of-fold)",
        "• metrics(): วัด Acc, Prec, Rec, F1 ทั้งแบบ all และ real_only",
        "• ฝึกใหม่บน split=='train' แล้วทดสอบบน Hold-out test 291 แถว [L192-197]",
    ]),
    ("5) รวมผล & สร้างตารางสรุป", "main(--aggregate) [L135-155]", NAVY, 6.45, 0.12, 6.0, 2.6, [
        "• รวมไฟล์ cv_fold_results_*.csv → หาค่าเฉลี่ย ± SD (cv_summary.csv)",
        "• รวมผล Hold-out → holdout_test_results.csv (พร้อม TN, FP, FN, TP)",
        "• หาโมเดล combined ที่ดีสุด (real_only) โหลด oof_*.npy มาสร้าง:",
        "  - confusion_matrix_best_real_only.csv",
        "  - per_source_best.csv (ความแม่นแยกตามแหล่งข้อมูล)",
    ]),
]
for title, sub, col, x0, y0, bw, bh, lines in steps_cv:
    ax.add_patch(FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.05", fc=LIGHT, ec=col, lw=1.3))
    ax.add_patch(FancyBboxPatch((x0, y0 + bh - 0.66), bw, 0.66, boxstyle="round,pad=0.02", fc=col, ec="none"))
    ax.text(x0 + 0.15, y0 + bh - 0.23, title, fontsize=11.3, fontweight="bold", color="white", va="center")
    ax.text(x0 + 0.15, y0 + bh - 0.50, sub, fontsize=8.3, color="#E2E8F0", va="center", family="DejaVu Sans Mono")
    for idx, ln in enumerate(lines):
        ax.text(x0 + 0.14, y0 + bh - 0.92 - idx * 0.30, ln, fontsize=9.2, color=NAVY, va="center")
# Clean arrows (strictly in white gaps, never crossing any box)
for (x1, y1, x2, y2) in [(4.04, 4.7, 4.31, 4.7), (8.24, 4.7, 8.51, 4.7), (6.19, 1.42, 6.41, 1.42)]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0))
ax.plot([10.5, 10.5, 3.15], [3.30, 3.04, 3.04], color=NAVY, lw=1.9)
ax.annotate("", xy=(3.15, 2.76), xytext=(3.15, 3.05), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.9))
save(fig, "13_script_run_sati_cv.png")

# ---------- 14) run_sati_extra.py architecture & comparison vs run_sati_cv.py ----------
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 12.6); ax.set_ylim(0, 6.2)
steps_ex = [
    ("1) โหลด & ตัดคำล่วงหน้าครั้งเดียว", "import prep + word_tokenize [L28-37]", BLUE, 0.15, 3.35, 3.85, 2.7, [
        "• นำเข้า prep() จาก run_sati_cv.py",
        "• ตัดคำ PyThaiNLP newmm เก็บไว้ใน",
        "  df['toks'] ครั้งเดียว (รัน 3 seed เร็วขึ้น)",
        "• ดึง hf_cols = คอลัมน์ขึ้นต้น 'hf_'",
        "• ใช้ ident = lambda x: x แทนการตัดคำซ้ำ",
    ]),
    ("2) สกัด & ต่อเวกเตอร์ (ต่อ Fold)", "tfidf() [L40-43] + feats() [L46-58]", GREEN, 4.35, 3.35, 3.85, 2.7, [
        "• tfidf(kind): รับ tokens จาก df['toks']",
        "  1–2 gram, min_df=2 (3k RF/XGB, 20k อื่น)",
        "• feats(): fit TF-IDF เฉพาะ tr เท่านั้น",
        "• ดึง tr/te[hf_cols] → log1p → Scale บน tr",
        "• hstack() สร้าง 3 ชุด:",
        "  context / content / both (ต่อเวกเตอร์)",
    ]),
    ("3) รันซ้ำ 3 Seeds + Probability", "MODELS [L61-67] + Loop [L70-90]", AMBER, 8.55, 3.35, 3.9, 2.7, [
        "• Linear SVM ครอบ CalibratedClassifierCV",
        "  เพื่อให้ออก predict_proba() ได้ทุกโมเดล!",
        "• รัน 3 seeds (42, 7, 2024) × 5 folds",
        "  = 15 รอบ/คู่ (วัด real_only เท่านั้น)",
        "• เพิ่ม AUC และ Brier score ใน",
        "  summary_real_only.csv",
    ]),
    ("4) วิเคราะห์เสริม 3 ส่วนตามคอมเมนต์สอบ", "Calibration [L92-109] | Error [L111-120] | Top Feat [L122-130]", NAVY, 0.15, 0.12, 6.75, 2.6, [
        "• Calibration & 3 สี: เฉลี่ย OOF prob โมเดล both ดีสุด (XGBoost) ข้าม 3 seed",
        "  → เทสเกณฑ์ 3 สี 6 ชุด (risk_levels.csv) + 10 ช่วง (calibration_bins.csv)",
        "• Error Analysis: คัด 15 แถว FN/FP ที่พลาดมั่นใจสุด + แยกรายแหล่ง (per_source.csv)",
        "• Top Features: ฝึก LR ทั้งชุด (both) ดึง lr.coef_[0] 15 คำ Normal + 15 คำ Scam",
        "  → บันทึก top_features_lr.csv + meta.json (TF-IDF=6,858, HF=25)",
    ]),
    ("สรุปจุดต่าง: run_sati_cv vs run_sati_extra", "Comparison: when to use each script", RED, 7.2, 0.12, 5.25, 2.6, [
        "• run_sati_cv.py: เช็กความนิ่งตาม proposal (1 seed)",
        "  มี Hold-out test 291 แถว + LinearSVC แบบดิบ",
        "• run_sati_extra.py: ตอบคอมเมนต์สอบ (3 seeds)",
        "  ออก predict_proba ทุกตัว, มี AUC, Brier, เกณฑ์ 3 สี,",
        "  ตัวอย่างทายผิด (FN/FP) และ Top Features",
    ]),
]
for title, sub, col, x0, y0, bw, bh, lines in steps_ex:
    ax.add_patch(FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.05", fc=LIGHT, ec=col, lw=1.3))
    ax.add_patch(FancyBboxPatch((x0, y0 + bh - 0.66), bw, 0.66, boxstyle="round,pad=0.02", fc=col, ec="none"))
    ax.text(x0 + 0.15, y0 + bh - 0.23, title, fontsize=10.8, fontweight="bold", color="white", va="center")
    ax.text(x0 + 0.15, y0 + bh - 0.50, sub, fontsize=8.2, color="#E2E8F0", va="center", family="DejaVu Sans Mono")
    for idx, ln in enumerate(lines):
        ax.text(x0 + 0.13, y0 + bh - 0.92 - idx * 0.30, ln, fontsize=8.9, color=NAVY, va="center")
for (x1, y1, x2, y2) in [(4.04, 4.7, 4.31, 4.7), (8.24, 4.7, 8.51, 4.7)]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0))
ax.plot([10.5, 10.5, 3.5], [3.30, 3.04, 3.04], color=NAVY, lw=1.9)
ax.annotate("", xy=(3.5, 2.76), xytext=(3.5, 3.05), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.9))
save(fig, "14_script_run_sati_extra.png")

# ---------- 15) Non-handcrafted columns schema (8 in ml_ready_v2 + 7 extra in cleaned) ----------
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.4)
cols_x = [0.15, 2.10, 3.55, 8.25]
hdrs = ["ชื่อคอลัมน์", "บทบาทใน ML", "ค่าที่รับได้ (ข้อมูลจริง v2.0)", "มีไว้ทำไม"]
ax.add_patch(FancyBboxPatch((0.08, 5.75), 12.84, 0.52, boxstyle="round,pad=0.02", fc=NAVY, ec="none"))
for xx, hh in zip(cols_x, hdrs):
    ax.text(xx, 6.01, hh, fontsize=10.5, fontweight="bold", color="white", va="center")

schema_rows = [
    ("text_masked", "ฟีเจอร์ X", GREEN, "ข้อความแทนที่ PII ด้วยแท็ก (1,723 ค่าไม่ซ้ำ)", "นำไปตัดคำ PyThaiNLP + สร้าง TF-IDF (ฝั่ง Context)"),
    ("label", "คำตอบ (y)", BLUE, "0 = normal (986),  1 = scam (1,233)", "เฉลยสำหรับสอนและวัดผลโมเดล (Scam = Positive)"),
    ("split", "ห้ามเป็น X", RED, "train (1,711) | val (217) | test (291)", "กำหนดหน้าที่แต่ละแถว (ฝึก / ปรับจูน / สอบจริง)"),
    ("group_id", "ห้ามเป็น X", RED, "GRP_xxxxxxxxxx (1,407 กลุ่ม)", "รวมข้อความคล้ายกันให้อยู่ฝั่งเดียวกัน กัน Leakage"),
    ("source_type", "ห้ามเป็น X", RED, "public_github | research_curated | real_ocr | aug", "ระบุแหล่งที่มา ใช้แยกวัดผลเฉพาะแถวจริง (real_only)"),
    ("label_status", "ห้ามเป็น X", RED, "auto_sourced | auto_augmented | needs_review (45)", "ติดตามสถานะการตรวจป้าย (45 แถวรอคนที่ 2 ตรวจ)"),
    ("id", "ห้ามเป็น X", RED, "SMS_00001 – SMS_02219 (ไม่ซ้ำ)", "รหัสอ้างอิงรายแถว ใช้ตามรอย error และคิวตรวจซ้ำ"),
    ("dataset_version", "ห้ามเป็น X", RED, "v2.0 (ทุกแถว)", "ระบุรุ่นชุดข้อมูล เพื่อให้การทดลองทำซ้ำได้ตรงกัน"),
]
for i, (cname, role, rcol, vals, why) in enumerate(schema_rows):
    yy = 5.18 - i * 0.54
    bg = LIGHT if i % 2 == 0 else "#FFFFFF"
    ax.add_patch(FancyBboxPatch((0.08, yy - 0.22), 12.84, 0.48, boxstyle="round,pad=0.01", fc=bg, ec="#E2E8F0", lw=0.7))
    ax.text(cols_x[0], yy + 0.02, cname, fontsize=9.1, fontweight="bold", color=NAVY, va="center", family="DejaVu Sans Mono")
    ax.add_patch(FancyBboxPatch((cols_x[1] - 0.04, yy - 0.14), 1.28, 0.32, boxstyle="round,pad=0.02", fc=rcol, ec="none"))
    ax.text(cols_x[1] + 0.60, yy + 0.02, role, fontsize=8.6, fontweight="bold", color="white", ha="center", va="center")
    ax.text(cols_x[2], yy + 0.02, vals, fontsize=8.3, color="#334155", va="center")
    ax.text(cols_x[3], yy + 0.02, why, fontsize=8.5, color=NAVY, va="center")

# Bottom strip: 7 extra columns in sati_dataset_cleaned.csv only
ax.add_patch(FancyBboxPatch((0.08, 0.12), 12.84, 0.92, boxstyle="round,pad=0.03", fc="#FFF7ED", ec=AMBER, lw=1.2))
ax.add_patch(FancyBboxPatch((0.08, 0.12), 0.16, 0.92, boxstyle="square,pad=0", fc=AMBER, ec="none"))
ax.text(0.40, 0.78, "อีก 7 คอลัมน์ที่มีเฉพาะในไฟล์เต็ม sati_dataset_cleaned.csv (40 คอลัมน์ — ตัดออกใน ml_ready_v2 และห้ามใช้เป็นฟีเจอร์ X):",
        fontsize=9.6, fontweight="bold", color="#9A3412", va="center")
ax.text(0.40, 0.38, "text (ข้อความอ่านง่ายลบ PII)  |  label_name (scam/normal)  |  category (15 หมวดย่อย — แยกคลาส 100% รั่วทันที!)  |  template_id (รหัสโครง v1)\nsource_ref (ชีต+แถวต้นฉบับใน xlsx)  |  reviewer (ผู้ตรวจป้าย)  |  evidence_ref (ไฟล์ภาพ/หลักฐานอ้างอิง)",
        fontsize=8.7, color=NAVY, va="center", linespacing=1.35)
save(fig, "15_non_hf_columns.png")

# ---------- 16) Deep dive: split (train/val/test) & source_type ----------
fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off"); ax.set_xlim(0, 13.0); ax.set_ylim(0, 6.4)
# Section 1 header: split
ax.text(0.15, 6.12, "1) คอลัมน์ split — แบ่งหน้าที่ของข้อมูลเป็น 3 ชุด (0 กลุ่ม group_id ซ้ำข้ามชุด)",
        fontsize=12.2, fontweight="bold", color=NAVY, va="center")

split_cards = [
    ("train — ชุดฝึกสอน (1,711 แถว)", "จริง 945 + สังเคราะห์ 766 (77%)", BLUE, 0.12, 4.05, [
        "• เปรียบเหมือน: หนังสือเรียนและแบบฝึกหัด",
        "• ทำอะไร: ใช้สอนโมเดล, fit TF-IDF และ",
        "  ปรับสเกลฟีเจอร์ (StandardScaler)",
        "• หมายเหตุ: ข้อมูลสังเคราะห์อยู่เฉพาะชุดนี้",
        "  เพื่อช่วยเพิ่มตัวอย่างตอนฝึกเท่านั้น",
    ]),
    ("val — ชุดตรวจสอบ/ปรับจูน (217 แถว)", "ข้อมูลจริง 100% (สังเคราะห์ 0)", AMBER, 4.48, 4.05, [
        "• เปรียบเหมือน: ข้อสอบซ้อมก่อนสอบจริง",
        "• ทำอะไร: ใช้ปรับ Hyperparameter,",
        "  เลือกโมเดล และทำ Probability Calibration",
        "• หมายเหตุ: ต้องเป็นของจริงล้วน เพื่อให้",
        "  ตัดสินใจเลือกโมเดลตรงกับการใช้งานจริง",
    ]),
    ("test — ชุดสอบจริงสุดท้าย (291 แถว)", "ข้อมูลจริง 100% (สังเคราะห์ 0)", GREEN, 8.84, 4.05, [
        "• เปรียบเหมือน: ข้อสอบปลายภาค (ห้ามเปิดดูก่อน)",
        "• ทำอะไร: วัดผลครั้งเดียวตอนจบ (Hold-out)",
        "  เพื่อพิสูจน์ว่าเจอ SMS ใหม่แล้วแม่นจริงไหม",
        "• หมายเหตุ: ห้ามนำผลชุดนี้ย้อนไปจูนโมเดล",
        "  เด็ดขาด ไม่งั้นจะเกิดการจำข้อสอบ (Overfit)",
    ]),
]
for title, sub, col, x0, cw, lines in split_cards:
    ax.add_patch(FancyBboxPatch((x0, 3.08), cw, 2.75, boxstyle="round,pad=0.04", fc=LIGHT, ec=col, lw=1.4))
    ax.add_patch(FancyBboxPatch((x0, 5.13), cw, 0.70, boxstyle="round,pad=0.02", fc=col, ec="none"))
    ax.text(x0 + 0.14, 5.60, title, fontsize=10.6, fontweight="bold", color="white", va="center")
    ax.text(x0 + 0.14, 5.31, sub, fontsize=8.8, color="#F1F5F9", va="center")
    for idx, ln in enumerate(lines):
        ax.text(x0 + 0.14, 4.86 - idx * 0.35, ln, fontsize=8.8, color=NAVY, va="center")
for (x1, x2) in [(4.20, 4.45), (8.56, 8.81)]:
    ax.annotate("", xy=(x2, 4.45), xytext=(x1, 4.45), arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0))

# Section 2 header: source_type
ax.text(0.15, 2.68, "2) คอลัมน์ source_type — แหล่งที่มา 4 แบบ (แยกข้อมูลจริง 1,453 แถว ออกจากสังเคราะห์ 766 แถว)",
        fontsize=12.0, fontweight="bold", color=NAVY, va="center")

src_cards = [
    ("public_github", "796 แถว (จริง)", GREEN, 0.12, 3.05, [
        "SMS ภาษาไทยจากแหล่ง",
        "สาธารณะบน GitHub",
        "อยู่ใน train / val / test",
    ]),
    ("research_curated", "428 แถว (จริง)", GREEN, 3.35, 3.05, [
        "SMS จริงที่คัดสรรจาก",
        "ชุดข้อมูลวิจัย (Fake/Real)",
        "อยู่ใน train / val / test",
    ]),
    ("real_ocr", "229 แถว (จริง)", GREEN, 6.58, 3.05, [
        "ดึงข้อความจากภาพแคป",
        "หน้าจอด้วย Typhoon OCR",
        "อยู่ใน train / val / test",
    ]),
    ("augmented_no_source", "766 แถว (สังเคราะห์)", RED, 9.81, 3.08, [
        "ข้อความสร้างเพิ่ม ไม่มีที่มา",
        "อยู่เฉพาะ train เท่านั้น",
        "ถูกตัดออกตอนวัด real_only",
    ]),
]
for title, sub, col, x0, cw, lines in src_cards:
    ax.add_patch(FancyBboxPatch((x0, 0.72), cw, 1.72, boxstyle="round,pad=0.04", fc=LIGHT, ec=col, lw=1.3))
    ax.add_patch(FancyBboxPatch((x0, 1.88), cw, 0.56, boxstyle="round,pad=0.02", fc=col, ec="none"))
    ax.text(x0 + 0.12, 2.25, title, fontsize=9.4, fontweight="bold", color="white", va="center", family="DejaVu Sans Mono")
    ax.text(x0 + 0.12, 2.00, sub, fontsize=8.8, color="#F8FAFC", va="center")
    for idx, ln in enumerate(lines):
        ax.text(x0 + 0.12, 1.62 - idx * 0.33, ln, fontsize=8.8, color=NAVY, va="center")

# Small footer note on label_status
ax.add_patch(FancyBboxPatch((0.12, 0.08), 12.77, 0.46, boxstyle="round,pad=0.02", fc="#EEF2FF", ec="#C7D2FE", lw=1.0))
ax.text(0.28, 0.31, "หมายเหตุ label_status:  auto_sourced (1,408 แถว ยึดตามแหล่งเดิม)  |  auto_augmented (766 แถว สังเคราะห์)  |  needs_second_review (45 แถว รอผู้ติดป้ายคนที่ 2 ตรวจยืนยัน)",
        fontsize=8.9, color=NAVY, va="center")
save(fig, "16_split_and_source_detail.png")

# =============== PPTX ===============
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]
FONT = "Tahoma"


def rgb(h): h = h.lstrip("#"); return RGBColor(int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16))


def tb(slide, x, y, w, h, text, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align; r = p.add_run(); r.text = ln
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = rgb(color); r.font.name = FONT
        p.space_after = Pt(4)
    return box


def rect(slide, x, y, w, h, color):
    s = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h)); s.fill.solid(); s.fill.fore_color.rgb = rgb(color); s.line.fill.background(); return s


def text_cards(title, cards, tag=None, cols=2, size=13):
    s = prs.slides.add_slide(blank)
    rect(s, 0, 0, 13.333, .12, BLUE)
    tb(s, .6, .25, 11.5, .8, title, 28, True)
    if tag: tb(s, 11.0, .33, 1.8, .5, tag, 14, True, BLUE, PP_ALIGN.RIGHT)
    rows = (len(cards) + cols - 1) // cols
    cw = (12.13 - .2 * (cols - 1)) / cols; ch = (6.0 - .12 * (rows - 1)) / rows
    for i, (k, body) in enumerate(cards):
        r, c = i // cols, i % cols; x = .6 + c * (cw + .2); y = 1.1 + r * (ch + .12)
        rect(s, x, y, cw, ch, LIGHT); rect(s, x, y, .09, ch, BLUE)
        tb(s, x + .22, y + .05, cw - .3, .4, k, size + 2, True, BLUE)
        tb(s, x + .22, y + .42, cw - .3, ch - .45, body, size, False, NAVY)
    tb(s, 12.2, 7.1, .8, .3, str(len(prs.slides)), 11, False, GREY, PP_ALIGN.RIGHT)
    return s


def chart_slide(num, title, img, caption_lines, tag=None):
    num = len(prs.slides) + 1
    s = prs.slides.add_slide(blank)
    rect(s, 0, 0, 13.333, .12, BLUE)
    tb(s, .6, .3, 11.5, .8, title, 30, True)
    if tag: tb(s, 11.0, .38, 1.8, .5, tag, 14, True, BLUE, PP_ALIGN.RIGHT)
    s.shapes.add_picture(str(CH / img), Inches(1.2), Inches(1.15), height=Inches(4.55))
    pic = s.shapes[-1]; pic.left = int((prs.slide_width - pic.width) / 2)
    rect(s, .6, 5.85, 12.13, 1.3, LIGHT)
    tb(s, .8, 5.9, 11.8, 1.2, caption_lines, 16, False, NAVY, anchor=MSO_ANCHOR.MIDDLE)
    tb(s, 12.2, 7.1, .8, .3, str(num), 11, False, GREY, PP_ALIGN.RIGHT)
    return s


# slide 1: title
s = prs.slides.add_slide(blank); rect(s, 0, 0, 13.333, 7.5, NAVY); rect(s, .8, 3.55, 2.2, .06, AMBER)
tb(s, .8, 2.0, 11.5, 1.5, "SATI: ความคืบหน้า Dataset ประจำสัปดาห์", 44, True, "#FFFFFF")
tb(s, .8, 3.8, 11.5, 1.2, ["ก่อน → หลัง: ทำอะไร ทำไมถึงทำ และผลที่ได้", "Dataset พร้อมเทรน/เทส ML แล้วหรือยัง"], 22, False, "#D5DBE8")
tb(s, .8, 6.4, 11.5, .5, "ระบบประเมินความเสี่ยงและแจ้งเตือน SMS หลอกลวงภาษาไทยด้วยการเรียนรู้ของเครื่อง", 15, False, "#9AA3B2")

# slide 2: summary answer (clean cards)
s = prs.slides.add_slide(blank); rect(s, 0, 0, 13.333, .12, BLUE); tb(s, .6, .3, 12, .8, "สรุปสัปดาห์นี้", 30, True)
cards = [("5,192 → 2,219", "จำนวนแถว (ตัดซ้ำและสังเคราะห์ที่รั่ว)", BLUE), ("72% → 34.5%", "สัดส่วนข้อมูลสังเคราะห์", RED),
         ("19.1% → 0%", "ข้อความเกือบซ้ำข้ามชุด (leakage)", GREEN), ("97.5% → ~95%", "F1: ตัวเลขที่เชื่อถือได้ขึ้น", NAVY)]
for i, (big, small, c) in enumerate(cards):
    x = .6 + i * 3.08; rect(s, x, 1.5, 2.9, 2.6, LIGHT); rect(s, x, 1.5, 2.9, .1, c)
    tb(s, x + .1, 1.9, 2.7, 1.0, big, 28, True, c, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE); tb(s, x + .15, 3.0, 2.6, 1.0, small, 15, False, NAVY, PP_ALIGN.CENTER)
rect(s, .6, 4.6, 12.13, 2.3, LIGHT)
tb(s, .9, 4.7, 11.6, 2.1, ["Dataset พร้อมเทรน/เทส ML แล้ว: ผ่าน 5-Fold Group CV ที่ไม่มี leakage ผลนิ่งทุกโมเดล (F1 92–95%)",
                           "ยังเหลือ 3 งานก่อนอ้างผลในเล่ม: ให้คนที่ 2 ตรวจ label (Cohen's κ), เก็บ Normal จริงที่มีลิงก์เพิ่ม, วัด OCR error",
                           "เหตุผลที่ตัวเลขลดลง: เป็นเรื่องปกติ เพราะเอาข้อมูลที่ทำให้ผลสูงเกินจริงออกแล้ว"], 17, False, NAVY, anchor=MSO_ANCHOR.MIDDLE)

# slide 3: glossary
s = prs.slides.add_slide(blank); rect(s, 0, 0, 13.333, .12, BLUE); tb(s, .6, .3, 12, .8, "คำสำคัญที่ใช้ในสัปดาห์นี้ (อธิบายสั้นๆ)", 30, True)
gl = [("group_id", "รหัสกลุ่มของข้อความที่เกือบเหมือนกัน (เช่น SMS เทมเพลตเดียวกันที่เปลี่ยนแค่ตัวเลข) ใช้ให้ข้อความกลุ่มเดียวกันอยู่ฝั่งเดียวกัน"),
      ("Data leakage", "ข้อความเกือบเหมือนกันอยู่ทั้ง train และ test โมเดลเลยจำคำตอบได้ ทำให้คะแนนสูงเกินจริง"),
      ("ข้อมูลสังเคราะห์", "ข้อความที่สร้างเพิ่มเอง ไม่มีแหล่งอ้างอิง ใช้ช่วยเฉพาะตอนฝึก ไม่ใช้วัดผล"),
      ("Context / Content", "Context = คำในข้อความ (TF-IDF)   Content = 25 ฟีเจอร์ เช่น มี URL ไหม มี OTP ไหม"),
      ("5-Fold CV", "แบ่งข้อมูล 5 ส่วน สลับกันเป็น test ทีละส่วน เพื่อดูว่าผลนิ่งหรือฟลุค"),
      ("Cohen's κ", "ค่าความสอดคล้องของผู้ติดป้ายสองคน ใช้พิสูจน์ว่า label น่าเชื่อถือ")]
for i, (k, v) in enumerate(gl):
    col, row = i % 2, i // 2; x = .6 + col * 6.15; y = 1.3 + row * 1.85
    rect(s, x, y, 5.95, 1.7, LIGHT); rect(s, x, y, .1, 1.7, BLUE)
    tb(s, x + .3, y + .1, 5.5, .5, k, 20, True, BLUE); tb(s, x + .3, y + .6, 5.5, 1.1, v, 15, False, NAVY)

chart_slide(4, "1. องค์ประกอบข้อมูล: ก่อน vs หลัง", "01_composition.png",
            ["ก่อน: 72% เป็นข้อมูลสังเคราะห์ที่ไม่มีแหล่งอ้างอิง ทำให้ผลทดสอบดูดีเกินจริงและกรรมการถามที่มาไม่ได้",
             "หลัง: ข้อมูลจริง 1,453 แถวครบทุกแถว สังเคราะห์เหลือ 34.5% ใช้ฝึกอย่างเดียว"], "ก่อน → หลัง")
chart_slide(5, "2. ตัดข้อมูลซ้ำและสังเคราะห์ที่ซ้ำซ้อน", "02_waterfall.png",
            ["ตัด 600 แถวสังเคราะห์ที่อยู่กลุ่มเดียวกับ val/test และจำกัดไม่เกิน 5 แถวต่อกลุ่ม (ตัดอีก 2,373 แถว)",
             "เหตุผล: ข้อความสังเคราะห์ที่เหมือนกันจำนวนมากทำให้โมเดลจำเทมเพลต ไม่ได้เรียนรู้ลักษณะของ scam จริง"], "ทำไมถึงตัด")
chart_slide(6, "3. Data leakage และตัวเลขที่สูงเกินจริง", "03_leakage.png",
            ["เดิมแบ่งด้วย template_id ยังพบ 19.1% ของแถว test เกือบเหมือนกับ train จึงเปลี่ยนเป็น group_id (1,407 กลุ่ม)",
             "ผลหลังกัน leakage ลดจาก 97.5% เหลือประมาณ 95% ซึ่งเป็นตัวเลขที่เชื่อถือได้มากกว่า"], "ก่อน → หลัง")
chart_slide(7, "4. การแบ่ง train / val / test", "04_split.png",
            ["val 217 และ test 291 แถวเป็นข้อมูลจริง 100% ไม่มีกลุ่มข้ามชุด (overlap = 0)",
             "เหตุผล: ผลที่รายงานต้องวัดกับข้อความจริง เพราะระบบจริงรับ SMS จริงจากผู้ใช้"], "ก่อน → หลัง")
chart_slide(8, "5. ปกปิด PII, ตัด shortcut และแก้ label ผิด", "05_pii_shortcut.png",
            ["ปกปิดเบอร์โทร, อีเมล, LINE ID, ชื่อบุคคล และตัด <#>/autofill ที่ปรากฏเฉพาะคลาส normal ซึ่งโมเดลจะเรียนลัดได้",
             "แก้ label ผิด 40 แถว (35 โปรโมชันจริงจาก scam เป็น normal, 5 พนัน/ดูดวงจาก normal เป็น scam)"], "ก่อน → หลัง")
chart_slide(9, "6. วิธีทดสอบ: Stratified Group 5-Fold", "06_fold.png",
            ["แบ่งข้อมูล 5 ส่วนตามกลุ่ม สลับให้แต่ละส่วนเป็น test หนึ่งครั้ง (ทุก fold มี scam ≈ 55.5% เท่ากัน)",
             "เหตุผล: ถ้าทุกรอบได้ผลใกล้กัน แปลว่า dataset นิ่งและไม่ได้ฟลุค เป็นวิธีที่ proposal ระบุไว้"], "วิธีทดสอบ")
chart_slide(0, "6.1 5-Fold: ผลแต่ละ fold ในตัวอย่างจริง", "06b_fold_results.png",
            ["ซ้าย: แบ่งได้ 5 fold ขนาดใกล้เคียงกัน (~444 แถว, ~282 กลุ่ม) ขวา: F1 ของแต่ละ fold บนแถวจริงใน test อยู่ระหว่าง 92.97–96.79 (เฉลี่ย 95.67, SD 1.56)",
             "Fold 4 ต่ำสุด (สีแดง) แสดงว่าบางกลุ่มยากกว่า แต่ยังอยู่ในช่วงความผันผวนที่ยอมรับได้ จึงถือว่า dataset นิ่ง"], "ตัวเลขจริง")
text_cards("6.2 5-Fold ทำงานอย่างไร (อ่านทีละขั้น)", [
    ("1) แบ่ง fold", ["ข้อมูล 2,219 แถว (1,407 กลุ่ม group_id) แบ่งเป็น 5 ส่วนแบบ Stratified Group", "ทั้งกลุ่มอยู่ส่วนเดียวกัน (กัน leakage) และสัดส่วน scam ใกล้กันทุกส่วน"]),
    ("2) รอบที่ k: แยก train / test", ["ใช้ 4 ส่วน (~1,775 แถว) เป็น train และอีก 1 ส่วน (~444 แถว) เป็น test", "สลับให้แต่ละส่วนได้เป็น test ครบ 5 รอบ ทุกแถวถูกทดสอบ 1 ครั้งพอดี"]),
    ("3) สร้างฟีเจอร์ใหม่ทุกรอบ", ["ตัดคำ (PyThaiNLP) แล้ว fit TF-IDF จาก train ของรอบนั้นเท่านั้น แล้วแปลง test", "ฟีเจอร์ 25 ตัวก็ทำ scaler จาก train เท่านั้น เพื่อไม่ให้ test รั่วเข้าไปอยู่ในการเรียน"]),
    ("4) ฝึกและทาย", ["ฝึกโมเดลด้วย train แล้วทาย test ที่โมเดลไม่เคยเห็น", "ทำแยกทุกคู่ (ชุดฟีเจอร์ × โมเดล) เช่น TF-IDF + Linear SVM"]),
    ("5) วัดผลบนแถวจริง", ["นับเฉพาะแถวที่เป็นข้อมูลจริงใน test (~290 แถว/รอบ, ตัดสังเคราะห์ออก)", "คำนวณ Accuracy, Precision, Recall, F1 โดยกำหนด Scam = Positive"]),
    ("6) ครบ 5 รอบ → ได้ 5 ค่า", ["ได้ F1 5 ค่าต่อโมเดล: 95.77, 96.59, 96.25, 92.97, 96.79", "รวมผลทายจากทุก fold เป็น out-of-fold prediction ของทุกแถว ใช้ทำ confusion matrix และตรวจ calibration"]),
    ("7) สรุปเป็น ค่าเฉลี่ย ± SD", ["เฉลี่ย 95.67%, SD 1.56% คือผลคาดว่าได้ประมาณนี้ และส่ายไปจากค่าเฉลี่ยประมาณ 1.5%", "SD ต่ำแปลว่าไม่ว่าจะแบ่งแบบไหนผลก็ใกล้กัน = dataset นิ่ง ไม่ใช่ฟลุค"]),
    ("8) นำผลไปทำอะไร", ["(ก) ตัดสินว่า dataset นิ่งและพร้อมหรือยัง  (ข) เทียบโมเดล/ชุดฟีเจอร์ด้วยเกณฑ์เดียวกัน", "(ค) เลือกโมเดลและปรับ hyperparameter  (ง) หลังเลือกแล้วฝึกใหม่ด้วย train ทั้งชุด แล้วทดสอบ test จริง 291 แถว ครั้งเดียว"]),
], "อ่านทำความเข้าใจ", size=12)
chart_slide(10, "7. เปรียบเทียบ Context / Content / ต่อเวกเตอร์ (ชุดปัจจุบัน v2.0)", "07_context_content.png",
            ["ตามคอมเมนต์ อ.จิ๊ก: Content อย่างเดียวด้อยกว่าชัด ส่วนการต่อเวกเตอร์ช่วยเฉพาะ XGBoost (+1.7 จุด)",
             "ข้อสรุป: โมเดลเชิงเส้นได้ผลดีสุดกับ TF-IDF ล้วน ส่วน XGBoost ได้ประโยชน์จาก 25 ฟีเจอร์"], "คอมเมนต์ อ.จิ๊ก")
chart_slide(11, "7.1 ต่อเวกเตอร์: ข้อมูลเก่า (v1) vs ข้อมูลปัจจุบัน (v2.0)", "07b_v1_vs_v2_concat.png",
            ["ชุดเก่า v1 คะแนนเฟ้อทุกโมเดล (95.7–96.8%) โดยเฉพาะ Content 25 ฟีเจอร์ที่ลดเฉลี่ย -5.3% เมื่อตัดสังเคราะห์ที่รั่วและ shortcut ออก",
             "เมื่อวัดบนข้อมูลจริงไร้รั่ว (v2.0) อันดับเปลี่ยน: XGBoost ลดลงน้อยสุด (-1.6%) และพลิกขึ้นอันดับ 1 ในแบบต่อเวกเตอร์ (F1 94.6%)"], "ก่อน → หลัง")
chart_slide(12, "8. เทียบ 5 โมเดล: ผลนิ่งหรือไม่ (v2.0 ปัจจุบัน)", "08_models.png",
            ["ทุกโมเดลได้ F1 ประมาณ 93–95% และ SD ต่ำ (1–2%) แสดงว่าสัญญาณแยก scam/normal อยู่ในข้อมูลจริง ไม่ขึ้นกับโมเดลใดโมเดลหนึ่ง",
             "ส่วนต่างของโมเดลอันดับบนอยู่ในช่วง 1 SD จึงเลือกโดยดูความอธิบายได้และการใช้งานจริงด้วย"], "คอมเมนต์ อ.น้ำฝน")
V1SD = {r[0]: r for r in rows2}
chart_slide(0, "8.1 เทียบ 5 โมเดล: ข้อมูลเก่า (v1) vs ปัจจุบัน (v2.0)", "08b_v1_vs_v2_models.png",
            ["v1 คะแนนสูงกว่า (ประมาณ 96–98%) แต่เป็นคะแนนที่ให้สังเคราะห์ซ้ำเทมเพลตช่วยดัน ส่วน v2.0 วัดบนแถวจริง ไม่รั่ว คะแนนจึงลดลงแต่เชื่อถือได้มากกว่า",
             "SD ของ v2.0 (1.2–1.7) สูงกว่า v1 (0.5–1.2) เล็กน้อย เพราะวัดบนแถวจริงแต่ละ fold เพียง ~290 แถว (v1 รวมสังเคราะห์ ~1,000 แถว) แต่ยังต่ำกว่า 2% ทุกโมเดล จึงยังถือว่านิ่ง", ], "ก่อน → หลัง")
chart_slide(13, "9. % ความเสี่ยงและเกณฑ์ 3 ระดับ", "09_calibration.png",
            ["% ความเสี่ยงคือค่า predict_proba ของ binary classifier และสีคือ threshold ที่ปรับได้ (ตามที่ตอบในการสอบ)",
             "ผลตรวจ: โซนเขียวมี scam ปน 3.7% โซนแดงเป็น scam จริง 95.5% ตัวเลข % จึงเรียงตามความเสี่ยงจริง"], "คำถามกรรมการ")
chart_slide(14, "10. Dataset พร้อมหรือยัง?", "10_readiness.png",
            ["พร้อมสำหรับเทรน/เทส ML แล้ว แต่ยังไม่ควรอ้างว่าสมบูรณ์จนกว่าจะมีคนที่ 2 ตรวจ label (label ส่วนใหญ่ยังเป็น auto_sourced)",
             "งานสัปดาห์หน้า: Blind review + Cohen's κ, อัปเดตตัวเลขใน SATI.pdf, เก็บ Normal จริงที่มีลิงก์, วัด OCR error"], "สรุป")

# ภาคผนวก (เก็บไว้อ่านเอง / เผื่ออาจารย์ถามเจาะ)
chart_slide(0, "ภาคผนวก ก: ค่าชี้วัด Accuracy / Precision / Recall / F1", "11_metrics_example.png",
            ["ตัวอย่างจริง: แถวจริง 1,453 แถว (TF-IDF + 25 ฟีเจอร์, Linear SVM, รวมทุก fold) Scam = Positive จึงต้องระวัง FN (scam หลุดไปหาผู้ใช้) และ FP (ข้อความปกติถูกเตือนผิด)",
             "F1 ใช้เป็นตัวหลักเพราะคลาสไม่สมดุลเล็กน้อย (scam 55.6%) และคำนึงทั้ง Precision และ Recall ไม่ใช่แค่ความถูกรวมอย่าง Accuracy"], "เก็บไว้อ่าน")
text_cards("ภาคผนวก ข: ศัพท์สถิติและการทดสอบที่ควรรู้ (เก็บไว้อ่าน)", [
    ("SD (ส่วนเบี่ยงเบนมาตรฐาน)", ["บอกว่าค่าในแต่ละ fold กระจายจากค่าเฉลี่ยเท่าไร ยิ่งต่ำยิ่งนิ่ง", "ตัวอย่าง: F1 95.67 ± 1.56 = แกว่งราว ±1.6 จุด (เกณฑ์ใช้งาน: ≤ 2%)"]),
    ("ค่าเฉลี่ย ± SD", ["รายงานคู่กันเสมอ ค่าเฉลี่ยบอกว่าแม่นแค่ไหน SD บอกว่านิ่งแค่ไหน", "ถ้าเฉลี่ยเท่ากัน ตัวที่ SD ต่ำกว่าจะเชื่อถือได้และพึ่งพาได้มากกว่า"]),
    ("seed / Random State", ["เลขกำหนดการสุ่มแบ่ง fold เปลี่ยน seed = แบ่งข้อมูลคนละแบบ", "จึงรันซ้ำ 3 seed (42, 7, 2024) แล้วเฉลี่ย เพื่อไม่ให้ผลขึ้นกับการสุ่มครั้งเดียว"]),
    ("AUC (ROC-AUC)", ["วัดว่าโมเดลเรียงคะแนน scam สูงกว่า normal ดีแค่ไหน โดยไม่ผูกกับเกณฑ์ 0.5", "1.0 = แยกได้สมบูรณ์, 0.5 = เดาสุ่ม (งานนี้ได้ประมาณ 0.98–0.99)"]),
    ("Hold-out test", ["ชุด test จริง 291 แถวที่กันไว้ตั้งแต่แรก ใช้ทดสอบครั้งเดียวตอนจบ", "ถ้า CV (ข้างใน) กับ Hold-out (ข้างนอก) ได้ใกล้กัน แปลว่าไม่ overfit"]),
    ("real_only vs all", ["real_only = วัดเฉพาะแถวจริง (ตัวเลขหลัก)  all = รวมแถวสังเคราะห์", "แถวสังเคราะห์ง่ายกว่าของจริง ถ้านับรวม คะแนนจะเฟ้อสูงเกินจริง"]),
    ("Out-of-fold (OOF) prediction", ["คำทายของแต่ละแถวตอนที่แถวนั้นเป็น test ใน fold นั้น (ไม่เคยถูกสอน)", "รวมครบ 5 fold ได้คำทายครบทุกแถว ใช้ทำ confusion matrix และ calibration"]),
    ("Calibration & Brier score", ["ดูว่าถ้าโมเดลบอกเสี่ยง 90% แล้วเป็น scam จริงใกล้ 90% หรือไม่", "Brier score ยิ่งต่ำยิ่งดี (0 = ประมาณความน่าจะเป็นได้สมบูรณ์)"]),
    ("Threshold และ trade-off FP/FN", ["เกณฑ์ปกติ 0.5 ลดเกณฑ์ = จับ scam มากขึ้น (Recall ↑) แต่เตือนผิดเพิ่ม (Precision ↓)", "เกณฑ์ 3 สี (เขียว/เหลือง/แดง) คือ threshold หลายชั้นที่แอดมินและผู้ใช้ปรับได้"]),
    ("Overfitting vs Generalization", ["Overfitting = จำข้อสอบเก่าเก่ง (train สูง) แต่เจอ SMS ใหม่แล้วทายพลาด", "Generalization = ทาย SMS ใหม่ที่ไม่เคยเห็นได้แม่น (เช็กจาก Group CV + Hold-out)"]),
], "เก็บไว้อ่าน", size=11.5)
chart_slide(0, "ภาคผนวก ค: ฟีเจอร์ทั้งหมดที่ใช้เทส (TF-IDF + 25 Handcrafted)", "12_all_features.png",
            ["25 ฟีเจอร์ (hf_01–hf_25) ถูกสกัดไว้ล่วงหน้าจากข้อความดิบก่อน mask ใน clean_and_verify_dataset.py (ฟังก์ชัน extract_handcrafted_25) เพื่อไม่ให้ค่าตัวเลข/ลิงก์กลายเป็น 0",
             "ตอนเทสจริงดึงเฉพาะ text_masked + hf_01–hf_25 เข้าโมเดล — ห้ามใช้ id, text, category, template_id, group_id, source_type, split เป็นฟีเจอร์"], "เก็บไว้อ่าน")
chart_slide(0, "ภาคผนวก ง: การทำงานของ run_sati_cv.py (ทีละ Method)", "13_script_run_sati_cv.png",
            ["หัวใจกันรั่วอยู่ที่ build_features(): ทั้ง TF-IDF (make_tfidf + PyThaiNLP newmm) และ Scaler ถูก .fit() ใหม่ทุก fold จาก train (tr) เท่านั้น",
             "ดึง 25 ฟีเจอร์ผ่านคอลัมน์ขึ้นต้น 'hf_' มาทำ log1p + Scale แล้วใช้ hstack() ต่อเวกเตอร์กับ TF-IDF ก่อนส่งเข้าโมเดล 5 ตัว + ทดสอบ Hold-out 291 แถว"], "เก็บไว้อ่าน")
chart_slide(0, "ภาคผนวก จ: การทำงานของ run_sati_extra.py (ทีละ Method)", "14_script_run_sati_extra.png",
            ["จุดต่างจาก run_sati_cv.py: ตัดคำเก็บใน df['toks'] ครั้งเดียวเพื่อรันซ้ำ 3 seed เร็วขึ้น และครอบ CalibratedClassifierCV ให้ Linear SVM ออกค่า % (predict_proba) ได้",
             "เพิ่มการวิเคราะห์ตามคอมเมนต์สอบ: AUC/Brier, เกณฑ์ความเสี่ยง 3 สี (เขียว/เหลือง/แดง), ตัวอย่างทายผิด (FN/FP) และน้ำหนัก Top Features ของ LR"], "เก็บไว้อ่าน")
chart_slide(0, "ภาคผนวก ฉ: คอลัมน์ทั้งหมดที่ไม่ได้อยู่ใน 25 Handcrafted", "15_non_hf_columns.png",
            ["ใน sati_dataset_ml_ready_v2.csv (33 คอลัมน์) มีเพียง text_masked และ hf_01–hf_25 ที่ใช้เป็นฟีเจอร์ X และ label เป็นคำตอบ y",
             "ส่วน split, group_id, source_type, label_status, id, dataset_version เป็นคอลัมน์กำกับและกันรั่ว — ห้ามส่งเข้าโมเดลเด็ดขาด (โดยเฉพาะ category ในไฟล์เต็มที่แยกคลาสได้ 100%)"], "เก็บไว้อ่าน")
chart_slide(0, "ภาคผนวก ช: เจาะลึก split (train / val / test) และ source_type", "16_split_and_source_detail.png",
            ["เหตุผลที่ต้องแยก split เป็น train / val / test: แยก 'ชุดฝึก' ออกจาก 'ชุดปรับจูน' และ 'ชุดสอบจริง' อย่างเด็ดขาด โดย val และ test เป็นข้อมูลจริง 100% ไม่มีกลุ่มซ้ำกับ train",
             "เหตุผลที่ต้องมี source_type: เพื่อกรองแถวสังเคราะห์ (augmented_no_source) ออกตอนวัดผล (real_only) และเช็กจุดอ่อนรายแหล่ง เช่น public_github และ real_ocr"], "เก็บไว้อ่าน")

out_pptx = HERE / "SATI_weekly_slides.pptx"
for _name in ("SATI_weekly_slides.pptx", "SATI_weekly_slides_v2.pptx", "SATI_weekly_slides_v3.pptx", "SATI_weekly_slides_v4.pptx"):
    try:
        out_pptx = HERE / _name; prs.save(out_pptx); break
    except PermissionError:
        continue
print("saved:", out_pptx.name)
