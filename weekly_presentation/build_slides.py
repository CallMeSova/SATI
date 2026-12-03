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

HERE = Path(__file__).parent
ROOT = HERE.parent
CH = HERE / "charts"; CH.mkdir(exist_ok=True)
EX = ROOT / "cv_results_extra"
V1 = ROOT / "cv_results_v1"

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
FULL = ROOT / "cv_results_full"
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

out_pptx = HERE / "SATI_weekly_slides.pptx"
for _name in ("SATI_weekly_slides.pptx", "SATI_weekly_slides_v2.pptx", "SATI_weekly_slides_v3.pptx", "SATI_weekly_slides_v4.pptx"):
    try:
        out_pptx = HERE / _name; prs.save(out_pptx); break
    except PermissionError:
        continue
print("saved:", out_pptx.name)
