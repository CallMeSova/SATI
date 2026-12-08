#!/usr/bin/env python3
"""SATI Unified Evaluation Report Generator (`make_report.py`).

Generates a standardized, reproducible evaluation report for ANY dataset version
after running `run_sati_cv.py`, `run_sati_extra.py`, and/or `run_sati_tune_val.py`.

Features:
  - Fixed template across every version (easy to compare at a glance).
  - Auto-detects the previous version as baseline (`ver4` -> `ver3`, `ver3` -> `ver2`),
    overridable with `--base verX` or `--base none`.
  - Default feature set: `combined` (TF-IDF + 25 Handcrafted Features); pass `--all-feats`
    to include all 3 feature sets (`tfidf`, `combined`, `hf`).
  - Every chart enforces:
      * Single clear comparison axis per panel
      * Consistent 3-line subtitle: วัดอะไร / เทียบอะไร / ข้อมูลที่ใช้ (N, scope)
      * Fixed project color palette (baseline=slate, current=teal, up=green, down=red)
      * Self-explanatory filenames: `<run>_vs_<base>__<chart>.png`
  - Zero duplicate chart files: outputs strictly to `results/<run>/report/`:
      * report.html   (self-contained executive dashboard, base64-embedded PNGs)
      * report.pdf    (print-ready PDF exported via Chrome/Edge headless)
      * summary.json  (machine-readable metrics, deltas & auto-summary)
      * charts/*.png  (up to 5 standardized 200-DPI PNG charts)

Usage:
  python -X utf8 scripts/make_report.py --run ver4
  python -X utf8 scripts/make_report.py --run ver4 --base ver3
  python -X utf8 scripts/make_report.py --run ver4 --all-feats
  python -X utf8 scripts/make_report.py --run ver2 --base none
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html as html_lib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = ROOT / "results"
DATASET_ROOT = ROOT / "dataset"

# ---------------------------------------------------------------------------
# Project-wide fixed visual palette & typography
# ---------------------------------------------------------------------------
NAVY = "#0F172A"
NAVY_2 = "#1E293B"
SLATE = "#475569"
MUTED = "#64748B"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
BG_SOFT = "#F8FAFC"

BASE_COL = "#64748B"   # Cool slate — ALWAYS baseline
RUN_COL = "#0D9488"    # Vibrant teal — ALWAYS current run
RUN_DARK = "#0F766E"
UP_COL = "#16A34A"     # Emerald — ALWAYS improved
DN_COL = "#DC2626"     # Crimson — ALWAYS regressed
AMBER = "#D97706"      # Amber — Yellow risk zone / warning
BLUE = "#2563EB"

MODELS_ALL = [
    "XGBoost",
    "Linear SVM",
    "Random Forest",
    "Multinomial NB",
    "Logistic Regression",
]

MODEL_SHORT = {
    "Linear SVM": "Linear SVM",
    "Logistic Regression": "Logistic Reg.",
    "Random Forest": "Random Forest",
    "Multinomial NB": "Multinomial NB",
    "XGBoost": "XGBoost",
}

FEAT_CV_TO_EX = {"tfidf": "context", "combined": "both", "hf": "content"}
FEAT_LABEL = {
    "combined": "Combined (TF-IDF + 25 HF)",
    "tfidf": "TF-IDF ล้วน (Context)",
    "hf": "Handcrafted 25 ตัว (Content)",
}
FEAT_SHORT = {"combined": "Combined", "tfidf": "TF-IDF", "hf": "HF 25"}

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
    "font.size": 10.2,
})


# ---------------------------------------------------------------------------
# Version & data loading helpers
# ---------------------------------------------------------------------------
def ver_sort_key(name: str) -> tuple[int, int, str]:
    m = re.match(r"^ver(\d+)(.*)$", name, re.I)
    if m:
        return (0, int(m.group(1)), m.group(2))
    return (1, 0, name)


def auto_detect_baseline(run_name: str, cv_subdir: str = "cv_5fold") -> str | None:
    """Pick the immediately preceding version folder under `results/` that has CV results."""
    candidates = []
    if RESULTS_ROOT.exists():
        for d in RESULTS_ROOT.iterdir():
            if not d.is_dir() or d.name == run_name:
                continue
            if (d / cv_subdir / "cv_summary.csv").exists() or (d / "cv_5fold" / "cv_summary.csv").exists():
                candidates.append(d.name)
    m = re.match(r"^ver(\d+)$", run_name, re.I)
    if m:
        cur_n = int(m.group(1))
        prev = []
        for c in candidates:
            mc = re.match(r"^ver(\d+)$", c, re.I)
            if mc and int(mc.group(1)) < cur_n:
                prev.append((int(mc.group(1)), c))
        if prev:
            prev.sort()
            return prev[-1][1]
    return None


def find_dataset_csv(ver_name: str, explicit_data: str | None = None, cv_subdir: str = "cv_5fold") -> Path | None:
    if explicit_data:
        p = Path(explicit_data)
        return p if p.exists() else (ROOT / p if (ROOT / p).exists() else None)
    vdir = DATASET_ROOT / ver_name
    if not vdir.exists():
        return None
    m = re.match(r"^ver(\d+)$", ver_name, re.I)
    num = m.group(1) if m else ""
    if "full" in cv_subdir.lower() and num:
        prefs = [f"v{num}_full.csv", f"v{num}_ml.csv", f"v{num}_balanced.csv"]
    elif num:
        prefs = [
            f"v{num}_balanced.csv",
            f"v{num}_ml.csv",
            f"v{num}_full.csv",
            f"sati_dataset_ml_ready_v{num}.csv",
            f"sati_dataset_cleaned_v{num}.csv",
        ]
    else:
        prefs = []
    for name in prefs:
        p = vdir / name
        if p.exists():
            return p
    csvs = sorted(vdir.glob("*.csv"))
    return csvs[0] if csvs else None


def load_dataset_info(ver_name: str, data_path: Path | None, meta: dict | None,
                      fold_df: pd.DataFrame | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "file": str(data_path.relative_to(ROOT)).replace("\\", "/") if data_path and data_path.is_relative_to(ROOT) else (data_path.name if data_path else None),
        "n_total": None,
        "n_normal": None,
        "n_scam": None,
        "scam_pct": None,
        "is_balanced_50_50": False,
        "n_real": None,
        "n_real_normal": None,
        "n_real_scam": None,
        "n_aug": None,
        "n_groups": None,
        "n_tfidf": meta.get("n_tfidf") if meta else None,
        "n_hf": meta.get("n_hf", 25) if meta else 25,
        "splits": {},
    }
    if data_path and data_path.exists():
        df = pd.read_csv(data_path)
        n_tot = len(df)
        n_scam = int((df["label"] == 1).sum())
        n_norm = int((df["label"] == 0).sum())
        info.update(
            n_total=n_tot,
            n_normal=n_norm,
            n_scam=n_scam,
            scam_pct=round(100.0 * n_scam / max(n_tot, 1), 1),
            is_balanced_50_50=(n_scam == n_norm and n_tot > 0),
        )
        if "source_type" in df.columns:
            real_df = df[df["source_type"] != "augmented_no_source"]
            info["n_real"] = int(len(real_df))
            info["n_real_normal"] = int((real_df["label"] == 0).sum())
            info["n_real_scam"] = int((real_df["label"] == 1).sum())
            info["n_aug"] = int(n_tot - len(real_df))
        if "group_id" in df.columns:
            info["n_groups"] = int(df["group_id"].nunique())
        if "split" in df.columns:
            for sp in ("train", "val", "test"):
                sub = df[df["split"] == sp]
                if len(sub):
                    sp_norm = int((sub["label"] == 0).sum())
                    sp_scam = int((sub["label"] == 1).sum())
                    sp_real = int((sub["source_type"] != "augmented_no_source").sum()) if "source_type" in sub.columns else len(sub)
                    info["splits"][sp] = {
                        "n": int(len(sub)),
                        "normal": sp_norm,
                        "scam": sp_scam,
                        "real_only": sp_real == len(sub),
                    }
    elif meta:
        info["n_total"] = meta.get("n_rows")
        info["n_real"] = meta.get("n_real")
        info["n_aug"] = (meta["n_rows"] - meta["n_real"]) if ("n_rows" in meta and "n_real" in meta) else None
        info["n_groups"] = meta.get("n_groups")
        info["scam_pct"] = meta.get("scam_pct")
        info["is_balanced_50_50"] = (meta.get("scam_pct") == 50.0)
    elif fold_df is not None and len(fold_df):
        info["n_total"] = int(fold_df["test_n"].sum())
        info["n_real"] = int(fold_df["test_real_n"].sum())
        info["scam_pct"] = round(float(fold_df["test_scam_pct"].mean()), 1)
    return info


def load_run_bundle(ver_name: str, cv_subdir: str = "cv_5fold",
                    extra_subdir: str = "cv_3seeds_extra",
                    tuned_subdir: str = "val_tuned",
                    explicit_data: str | None = None) -> dict[str, Any]:
    """Load all available result artifacts for a single version folder."""
    vroot = RESULTS_ROOT / ver_name
    cv_dir = vroot / cv_subdir
    if not (cv_dir / "cv_summary.csv").exists() and cv_subdir != "cv_5fold":
        cv_dir = vroot / "cv_5fold"
    if not (cv_dir / "cv_summary.csv").exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ {vroot / cv_subdir / 'cv_summary.csv'} — กรุณารัน run_sati_cv.py --aggregate ก่อน")

    ex_dir = vroot / extra_subdir
    has_extra = (ex_dir / "summary_real_only.csv").exists()

    tu_dir = vroot / tuned_subdir
    has_tuned = (tu_dir / "test_final_comparison.csv").exists()

    meta = None
    if (ex_dir / "meta.json").exists():
        meta = json.loads((ex_dir / "meta.json").read_text(encoding="utf-8"))

    fold_df = pd.read_csv(cv_dir / "fold_composition.csv") if (cv_dir / "fold_composition.csv").exists() else None
    data_path = find_dataset_csv(ver_name, explicit_data=explicit_data, cv_subdir=cv_subdir)
    ds_info = load_dataset_info(ver_name, data_path, meta, fold_df)

    cv_summary = pd.read_csv(cv_dir / "cv_summary.csv")
    holdout = pd.read_csv(cv_dir / "holdout_test_results.csv") if (cv_dir / "holdout_test_results.csv").exists() else None
    cm_oof = pd.read_csv(cv_dir / "confusion_matrix_best_real_only.csv", index_col=0) if (cv_dir / "confusion_matrix_best_real_only.csv").exists() else None
    per_src_cv = pd.read_csv(cv_dir / "per_source_best.csv") if (cv_dir / "per_source_best.csv").exists() else None

    ex_summary = pd.read_csv(ex_dir / "summary_real_only.csv") if has_extra else None
    cal_bins = pd.read_csv(ex_dir / "calibration_bins.csv") if (has_extra and (ex_dir / "calibration_bins.csv").exists()) else None
    risk_levels = pd.read_csv(ex_dir / "risk_levels.csv") if (has_extra and (ex_dir / "risk_levels.csv").exists()) else None
    per_src_ex = pd.read_csv(ex_dir / "per_source.csv") if (has_extra and (ex_dir / "per_source.csv").exists()) else None

    tuned_df = pd.read_csv(tu_dir / "test_final_comparison.csv") if has_tuned else None

    return {
        "name": ver_name,
        "label": ver_name.replace("ver", "ver.") if re.match(r"^ver\d+$", ver_name) else ver_name,
        "cv_dir": cv_dir,
        "has_extra": has_extra,
        "has_tuned": has_tuned,
        "dataset": ds_info,
        "cv_summary": cv_summary,
        "holdout": holdout,
        "cm_oof": cm_oof,
        "per_src_cv": per_src_cv,
        "fold_df": fold_df,
        "ex_summary": ex_summary,
        "cal_bins": cal_bins,
        "risk_levels": risk_levels,
        "per_src_ex": per_src_ex,
        "tuned_df": tuned_df,
    }


# ---------------------------------------------------------------------------
# Chart helper: consistent 3-line subtitle block
# ---------------------------------------------------------------------------
def apply_standard_header(fig: plt.Figure, title: str, what: str, compare: str, data_note: str,
                          top_margin: float = 0.76) -> None:
    """Applies the standardized title + 3-line subtitle block to EVERY chart."""
    fig.subplots_adjust(top=top_margin)
    fig.text(0.015, 0.985, title, fontsize=12.8, fontweight="bold", color=NAVY, va="top", ha="left")
    sub = f"วัดอะไร: {what}\nเทียบ: {compare}\nข้อมูล: {data_note}"
    fig.text(0.015, 0.930, sub, fontsize=8.6, color=SLATE, va="top", ha="left", linespacing=1.40)


def save_chart(fig: plt.Figure, out_dir: Path, filename: str) -> Path:
    path = out_dir / filename
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.22)
    plt.close(fig)
    return path


def fmt_n(n: int | None) -> str:
    return f"{n:,}" if n is not None else "—"


def ordered_models_for_cv(df_cv: pd.DataFrame, feat_set: str, scope: str = "real_only") -> list[str]:
    sub = df_cv[(df_cv.scope == scope) & (df_cv.feat_set == feat_set)].sort_values("f1_mean", ascending=False)
    return list(sub["model"])


# ---------------------------------------------------------------------------
# Standardized Charts (4 core + 1 optional per-source = max 5)
# ---------------------------------------------------------------------------
def chart_1_cv5_f1(run: dict, base: dict | None, feats: list[str], scope: str,
                   charts_dir: Path, prefix: str) -> dict[str, str]:
    """Chart 1: Model ranking via 5-Fold Stratified Group CV (F1 ± SD)."""
    fname = f"{prefix}__cv5_f1_by_model.png"
    n_panels = len(feats)
    fig_w = 10.6 if n_panels == 1 else 15.2
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 5.15), sharey=(n_panels > 1))
    if n_panels == 1:
        axes = [axes]

    all_lows, all_highs = [], []
    for fset in feats:
        sr = run["cv_summary"][(run["cv_summary"].scope == scope) & (run["cv_summary"].feat_set == fset)]
        all_lows.extend(((sr["f1_mean"] - sr["f1_std"]) * 100).tolist())
        all_highs.extend(((sr["f1_mean"] + sr["f1_std"]) * 100).tolist())
        if base:
            sb = base["cv_summary"][(base["cv_summary"].scope == scope) & (base["cv_summary"].feat_set == fset)]
            all_lows.extend(((sb["f1_mean"] - sb["f1_std"]) * 100).tolist())
            all_highs.extend(((sb["f1_mean"] + sb["f1_std"]) * 100).tolist())

    ymin = max(50.0, np.floor((min(all_lows) - 3.5) / 2.0) * 2.0)
    ymax = min(101.5, np.ceil((max(all_highs) + 2.6) / 1.0) * 1.0)

    wins_tot, pairs_tot = 0, 0
    for ax, fset in zip(axes, feats):
        models = ordered_models_for_cv(run["cv_summary"], fset, scope)
        sr = run["cv_summary"][(run["cv_summary"].scope == scope) & (run["cv_summary"].feat_set == fset)].set_index("model")
        mr = [sr.loc[m, "f1_mean"] * 100 for m in models]
        er = [sr.loc[m, "f1_std"] * 100 for m in models]
        x = np.arange(len(models))

        if base:
            sb = base["cv_summary"][(base["cv_summary"].scope == scope) & (base["cv_summary"].feat_set == fset)].set_index("model")
            mb = [sb.loc[m, "f1_mean"] * 100 if m in sb.index else np.nan for m in models]
            eb = [sb.loc[m, "f1_std"] * 100 if m in sb.index else 0.0 for m in models]
            w = 0.36
            ax.bar(x - w / 2, mb, w, yerr=eb, capsize=3.5, color=BASE_COL,
                   label=f"{base['label']} (baseline, N_real={fmt_n(base['dataset']['n_real'])})",
                   error_kw={"ecolor": "#334155", "lw": 1.1})
            ax.bar(x + w / 2, mr, w, yerr=er, capsize=3.5, color=RUN_COL,
                   label=f"{run['label']} (ปัจจุบัน, N_real={fmt_n(run['dataset']['n_real'])})",
                   error_kw={"ecolor": "#115E59", "lw": 1.1})
            for i in range(len(models)):
                if not np.isnan(mb[i]):
                    diff = mr[i] - mb[i]
                    pairs_tot += 1
                    if diff > 0:
                        wins_tot += 1
                    top_y = max(mb[i] + eb[i], mr[i] + er[i]) + (ymax - ymin) * 0.025
                    ax.text(x[i], top_y, f"{diff:+.2f}%", ha="center", va="bottom",
                            fontsize=8.8 if n_panels == 1 else 7.9,
                            fontweight="bold", color=UP_COL if diff >= 0 else DN_COL)
                    yb_in = mb[i] - eb[i] - (ymax - ymin) * 0.028
                    if yb_in > ymin + 1.0:
                        ax.text(x[i] - w / 2, yb_in, f"{mb[i]:.2f}" if n_panels == 1 else f"{mb[i]:.1f}",
                                ha="center", va="top", fontsize=7.9 if n_panels == 1 else 7.0,
                                color="white", fontweight="bold")
                yr_in = mr[i] - er[i] - (ymax - ymin) * 0.028
                if yr_in > ymin + 1.0:
                    ax.text(x[i] + w / 2, yr_in, f"{mr[i]:.2f}" if n_panels == 1 else f"{mr[i]:.1f}",
                            ha="center", va="top", fontsize=7.9 if n_panels == 1 else 7.0,
                            color="white", fontweight="bold")
        else:
            w = 0.54
            ax.bar(x, mr, w, yerr=er, capsize=4, color=RUN_COL,
                   label=f"{run['label']} (N_real={fmt_n(run['dataset']['n_real'])})",
                   error_kw={"ecolor": "#115E59", "lw": 1.2})
            for i in range(len(models)):
                ax.text(x[i], mr[i] + er[i] + (ymax - ymin) * 0.025, f"{mr[i]:.2f}%\n(±{er[i]:.2f})",
                        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=RUN_DARK)

        ax.set_xticks(x)
        short_lbls = [MODEL_SHORT.get(m, m).replace(" ", "\n") if n_panels > 1 else MODEL_SHORT.get(m, m) for m in models]
        ax.set_xticklabels(short_lbls, fontsize=9.4 if n_panels == 1 else 8.3, fontweight="bold", color=NAVY)
        ax.set_ylim(ymin, ymax)
        ax.xaxis.grid(False)
        if n_panels > 1:
            ax.set_title(FEAT_LABEL[fset], fontsize=10.6, fontweight="bold", color=NAVY, pad=8)

    axes[0].set_ylabel("F1-Score (%, Mean ± SD)", fontweight="bold", color=SLATE)
    axes[-1].legend(loc="lower right", frameon=True, facecolor=BG_SOFT, edgecolor=BORDER, fontsize=8.6)

    if base:
        title = f"1. จัดอันดับโมเดล 5-Fold CV (F1 ± SD) — {run['label']} ชนะ {base['label']} {wins_tot}/{pairs_tot} คู่"
        compare = f"{run['label']} vs {base['label']} (baseline) เรียงจากโมเดล F1 สูงสุดไปต่ำสุดของ {run['label']}"
        data_note = (f"scope={scope}, Stratified Group 5-Fold (seed=42) | "
                     f"{base['label']} N_real={fmt_n(base['dataset']['n_real'])} vs {run['label']} N_real={fmt_n(run['dataset']['n_real'])}")
    else:
        title = f"1. จัดอันดับโมเดล 5-Fold CV (F1 ± SD) — {run['label']}"
        compare = f"5 โมเดล ML ภายใน {run['label']} เรียงจาก F1 สูงสุดไปต่ำสุด"
        data_note = f"scope={scope}, Stratified Group 5-Fold (seed=42) | N_total={fmt_n(run['dataset']['n_total'])}, N_real={fmt_n(run['dataset']['n_real'])}"

    feat_desc = FEAT_LABEL[feats[0]] if len(feats) == 1 else "ครบ 3 ชุดฟีเจอร์ (TF-IDF / Combined / HF 25)"
    fig.tight_layout(rect=[0, 0, 1, 0.78])
    apply_standard_header(fig, title, f"F1-Score (Mean ± SD) ของชุดฟีเจอร์ {feat_desc}", compare, data_note,
                          top_margin=0.77 if n_panels == 1 else 0.74)
    path = save_chart(fig, charts_dir, fname)
    return {
        "key": "cv5_f1",
        "title": "1. จัดอันดับโมเดล 5-Fold CV (F1 ± SD)",
        "filename": fname,
        "path": str(path),
        "caption": f"เรียงตาม F1 เฉลี่ยบน {scope} · สีเทา=baseline, สีเขียวเทียล={run['label']}" if base else f"เรียงตาม F1 เฉลี่ยบน {scope}",
    }


def chart_2_dumbbell_3seeds(run: dict, base: dict | None, feats: list[str],
                            charts_dir: Path, prefix: str) -> dict[str, str] | None:
    """Chart 2: Multi-seed stability dumbbell plot (F1, ROC-AUC, Brier Score)."""
    if not run["has_extra"]:
        return None
    use_base = bool(base and base["has_extra"])
    fname = f"{prefix}__dumbbell_f1_auc_brier.png"

    labels, f1_r, auc_r, br_r = [], [], [], []
    f1_b, auc_b, br_b = [], [], []
    group_breaks = []

    for fi, fset in enumerate(feats):
        fkey = FEAT_CV_TO_EX[fset]
        sr = run["ex_summary"][run["ex_summary"].feat == fkey].sort_values("f1_mean", ascending=False).set_index("model")
        sb = base["ex_summary"][base["ex_summary"].feat == fkey].set_index("model") if use_base else None
        for m in sr.index:
            lbl = MODEL_SHORT.get(m, m) if len(feats) == 1 else f"{FEAT_SHORT[fset]} | {MODEL_SHORT.get(m, m)}"
            labels.append(lbl)
            f1_r.append(float(sr.loc[m, "f1_mean"]) * 100)
            auc_r.append(float(sr.loc[m, "auc_mean"]))
            br_r.append(float(sr.loc[m, "brier_mean"]))
            if sb is not None and m in sb.index:
                f1_b.append(float(sb.loc[m, "f1_mean"]) * 100)
                auc_b.append(float(sb.loc[m, "auc_mean"]))
                br_b.append(float(sb.loc[m, "brier_mean"]))
            else:
                f1_b.append(np.nan); auc_b.append(np.nan); br_b.append(np.nan)
        if fi < len(feats) - 1:
            group_breaks.append(len(labels))

    n_rows = len(labels)
    y = np.arange(n_rows)[::-1]
    fig_h = 4.65 if n_rows <= 5 else 7.1
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, fig_h), sharey=True)

    def draw_panel(ax, vr, vb, higher_better: bool, fmt: str, dfmt: str, xlabel: str, ptitle_base: str):
        valid_vals = [v for v in vr + (vb if use_base else []) if not np.isnan(v)]
        span = max(max(valid_vals) - min(valid_vals), 0.01)
        has_left_long = use_base and any(not np.isnan(vb[i]) and vr[i] < vb[i] for i in range(n_rows))
        has_right_long = use_base and any(not np.isnan(vb[i]) and vr[i] >= vb[i] for i in range(n_rows))
        pad_l = span * (0.78 if has_left_long else 0.42)
        pad_r = span * (0.78 if has_right_long else 0.42)
        wins, tot = 0, 0
        for i in range(n_rows):
            if use_base and not np.isnan(vb[i]):
                d = vr[i] - vb[i]
                imp = (d > 0) if higher_better else (d < 0)
                tot += 1
                if imp:
                    wins += 1
                col = UP_COL if imp else DN_COL
                ax.plot([vb[i], vr[i]], [y[i], y[i]], color=col, lw=2.5, alpha=0.85)
                off = span * 0.035
                if (vr[i] >= vb[i]):
                    ax.text(vb[i] - off, y[i], fmt.format(vb[i]), va="center", ha="right",
                            fontsize=7.6 if n_rows <= 5 else 6.8, color=SLATE)
                    ax.text(vr[i] + off, y[i], f"{fmt.format(vr[i])} ({dfmt.format(d)})", va="center", ha="left",
                            fontsize=7.8 if n_rows <= 5 else 6.9, color=col, fontweight="bold")
                else:
                    ax.text(vb[i] + off, y[i], fmt.format(vb[i]), va="center", ha="left",
                            fontsize=7.6 if n_rows <= 5 else 6.8, color=SLATE)
                    ax.text(vr[i] - off, y[i], f"{fmt.format(vr[i])} ({dfmt.format(d)})", va="center", ha="right",
                            fontsize=7.8 if n_rows <= 5 else 6.9, color=col, fontweight="bold")
            else:
                off = span * 0.04
                ax.text(vr[i] + off, y[i], fmt.format(vr[i]), va="center", ha="left",
                        fontsize=8.2, color=RUN_DARK, fontweight="bold")

        if use_base:
            ax.scatter(vb, y, color=BASE_COL, s=74 if n_rows <= 5 else 54, zorder=4, label=f"{base['label']} (baseline)")
        ax.scatter(vr, y, color=RUN_COL, s=86 if n_rows <= 5 else 62, zorder=5, label=f"{run['label']} (ปัจจุบัน)")
        ax.set_xlim(min(valid_vals) - pad_l, max(valid_vals) + pad_r)
        ax.set_xlabel(xlabel, fontweight="bold", color=SLATE, fontsize=9.2)
        tag = f" (ดีขึ้น {wins}/{tot})" if use_base else ""
        ax.set_title(f"{ptitle_base}{tag}", fontweight="bold", color=NAVY, fontsize=10.5, pad=8)
        for gb in group_breaks:
            ax.axhline(n_rows - gb - 0.5, color=BORDER, lw=1.0)
        return wins, tot

    w_f1, t_f1 = draw_panel(ax1, f1_r, f1_b, True, "{:.2f}", "{:+.2f}%", "F1-Score (%) — สูงกว่าดีกว่า", "F1-Score")
    w_auc, t_auc = draw_panel(ax2, auc_r, auc_b, True, "{:.4f}", "{:+.4f}", "ROC-AUC — สูงกว่าดีกว่า", "ROC-AUC")
    w_br, t_br = draw_panel(ax3, br_r, br_b, False, "{:.4f}", "{:+.4f}", "Brier Score — ต่ำกว่าดีกว่า", "Brier Score ↓")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.6 if n_rows <= 5 else 8.4, fontweight="bold", color=NAVY)
    ax3.legend(loc="lower left" if n_rows <= 5 else "lower right", frameon=True,
               facecolor=BG_SOFT, edgecolor=BORDER, fontsize=8.5)

    feat_desc = FEAT_LABEL[feats[0]] if len(feats) == 1 else "ครบ 3 ชุดฟีเจอร์"
    if use_base:
        title = f"2. เปรียบเทียบ 3 Seeds × 5 Folds (F1 / AUC / Brier) — {run['label']} vs {base['label']}"
        compare = f"{run['label']} เทียบ {base['label']} | ดีขึ้น F1: {w_f1}/{t_f1}, AUC: {w_auc}/{t_auc}, Brier: {w_br}/{t_br}"
        data_note = f"scope=real_only, 3 seeds (42, 7, 2024) × 5 folds = 15 folds | {base['label']} N_real={fmt_n(base['dataset']['n_real'])} vs {run['label']} N_real={fmt_n(run['dataset']['n_real'])}"
    else:
        title = f"2. เสถียรภาพ 3 Seeds × 5 Folds (F1 / AUC / Brier) — {run['label']}"
        compare = f"เปรียบเทียบ 3 ตัวชี้วัดหลักของ {run['label']} (ไม่มี baseline)"
        data_note = f"scope=real_only, 3 seeds (42, 7, 2024) × 5 folds = 15 folds | N_real={fmt_n(run['dataset']['n_real'])}"

    fig.tight_layout(rect=[0, 0, 1, 0.75 if n_rows <= 5 else 0.83])
    apply_standard_header(fig, title, f"ค่าเฉลี่ย F1-Score, ROC-AUC และ Brier Score ({feat_desc})",
                          compare, data_note, top_margin=0.71 if n_rows <= 5 else 0.81)
    path = save_chart(fig, charts_dir, fname)
    return {
        "key": "dumbbell_3seeds",
        "title": "2. เปรียบเทียบ 3 Seeds × 5 Folds (F1 / AUC / Brier)",
        "filename": fname,
        "path": str(path),
        "caption": "เส้นสีเขียว = ver ปัจจุบันดีขึ้น, เส้นสีแดง = แย่ลง (Brier ยิ่งต่ำยิ่งดี)" if use_base else "ค่าเฉลี่ยจาก 15 folds บน real_only",
    }


def chart_3_holdout_and_cm(run: dict, base: dict | None, feats: list[str],
                           charts_dir: Path, prefix: str) -> dict[str, str] | None:
    """Chart 3: Hold-out Test F1 (with FP/FN) + Confusion Matrix of Best Model."""
    if run["holdout"] is None:
        return None
    use_base = bool(base and base["holdout"] is not None)
    fname = f"{prefix}__holdout_cm_and_f1.png"

    primary_feat = "combined" if "combined" in feats else feats[0]
    hr = run["holdout"][run["holdout"].feat_set == primary_feat].sort_values("f1", ascending=False).set_index("model")
    hb = base["holdout"][base["holdout"].feat_set == primary_feat].set_index("model") if use_base else None
    models = list(hr.index)
    best_model = models[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.75), gridspec_kw={"width_ratios": [1.55, 1.0]})
    y = np.arange(len(models))[::-1]

    vr = [float(hr.loc[m, "f1"]) * 100 for m in models]
    if use_base and hb is not None:
        vb = [float(hb.loc[m, "f1"]) * 100 if m in hb.index else np.nan for m in models]
        h = 0.36
        ax1.barh(y + h / 2, vb, h, color=BASE_COL, label=f"{base['label']} (N_test={int(hb.iloc[0][['TN','FP','FN','TP']].sum())})")
        ax1.barh(y - h / 2, vr, h, color=RUN_COL, label=f"{run['label']} (N_test={int(hr.iloc[0][['TN','FP','FN','TP']].sum())})")
        all_v = vr + [v for v in vb if not np.isnan(v)]
        for i, m in enumerate(models):
            fp_r, fn_r = int(hr.loc[m, "FP"]), int(hr.loc[m, "FN"])
            if not np.isnan(vb[i]):
                fp_b, fn_b = int(hb.loc[m, "FP"]), int(hb.loc[m, "FN"])
                d = vr[i] - vb[i]
                ax1.text(vb[i] + 0.18, y[i] + h / 2, f"{vb[i]:.2f}% (FP {fp_b}/FN {fn_b})",
                         va="center", fontsize=8.0, color=SLATE)
                ax1.text(vr[i] + 0.18, y[i] - h / 2, f"{vr[i]:.2f}% (FP {fp_r}/FN {fn_r})  {d:+.2f}%",
                         va="center", fontsize=8.0, color=UP_COL if d >= 0 else DN_COL, fontweight="bold")
            else:
                ax1.text(vr[i] + 0.18, y[i] - h / 2, f"{vr[i]:.2f}% (FP {fp_r}/FN {fn_r})",
                         va="center", fontsize=8.0, color=RUN_DARK, fontweight="bold")
    else:
        all_v = vr
        ax1.barh(y, vr, 0.52, color=RUN_COL, label=f"{run['label']}")
        for i, m in enumerate(models):
            fp_r, fn_r = int(hr.loc[m, "FP"]), int(hr.loc[m, "FN"])
            ax1.text(vr[i] + 0.2, y[i], f"{vr[i]:.2f}% (FP {fp_r} / FN {fn_r})",
                     va="center", fontsize=8.4, color=RUN_DARK, fontweight="bold")

    xmin = max(50.0, np.floor((min(all_v) - 4.0) / 2.0) * 2.0)
    xmax = min(109.0, max(all_v) + (8.2 if use_base else 6.0))
    ax1.set_xlim(xmin, xmax)
    ax1.set_yticks(y)
    ax1.set_yticklabels([MODEL_SHORT.get(m, m) for m in models], fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Hold-out Test F1-Score (%)", fontweight="bold", color=SLATE)
    ax1.set_title(f"Hold-out Test F1 — {FEAT_SHORT[primary_feat]} (ค่า Default)", fontweight="bold", color=NAVY, pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=True,
               facecolor=BG_SOFT, edgecolor=BORDER, fontsize=8.4)
    ax1.yaxis.grid(False)

    # Right panel: Confusion matrix of the BEST hold-out model in current run
    br = hr.loc[best_model]
    cm = np.array([[int(br["TN"]), int(br["FP"])], [int(br["FN"]), int(br["TP"])]])
    colors_cm = np.array([[0.85, 0.15], [0.15, 0.85]])
    ax2.imshow(colors_cm, cmap="RdYlGn", vmin=0, vmax=1, alpha=0.35, aspect="auto")
    ax2.grid(False)
    for sp in ("top", "right", "bottom", "left"):
        ax2.spines[sp].set_visible(True)
        ax2.spines[sp].set_color(BORDER)
    ax2.axhline(0.5, color=BORDER, lw=1.2)
    ax2.axvline(0.5, color=BORDER, lw=1.2)

    cell_labels = [["TN (ทายถูก Normal)", "FP (แจ้งเตือนผิด)"], ["FN (Scam หลุด!)", "TP (จับ Scam ถูก)"]]
    row_sums = cm.sum(axis=1)
    for r_i in range(2):
        for c_i in range(2):
            val = cm[r_i, c_i]
            pct = 100.0 * val / max(row_sums[r_i], 1)
            tcol = "#166534" if r_i == c_i else "#991B1B"
            ax2.text(c_i, r_i - 0.08, f"{val:,}", ha="center", va="center",
                     fontsize=21, fontweight="bold", color=tcol)
            ax2.text(c_i, r_i + 0.16, f"{pct:.1f}%", ha="center", va="center",
                     fontsize=9.8, fontweight="bold", color=tcol)
            ax2.text(c_i, r_i + 0.34, cell_labels[r_i][c_i], ha="center", va="center",
                     fontsize=8.2, color=SLATE)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["ทายว่า Normal", "ทายว่า Scam"], fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels([f"จริง: Normal\n(n={row_sums[0]})", f"จริง: Scam\n(n={row_sums[1]})"],
                        fontsize=9.6, fontweight="bold", color=NAVY)
    ax2.set_title(f"Confusion Matrix โมเดลอันดับ 1\n{best_model} ({run['label']}, F1={br['f1']*100:.2f}%)",
                  fontweight="bold", color=NAVY, fontsize=10.2, pad=10)

    n_test_r = int(cm.sum())
    n_test_b = int(hb.iloc[0][["TN", "FP", "FN", "TP"]].sum()) if (use_base and hb is not None) else None
    title = f"3. ผล Hold-out Test จริง และ Confusion Matrix — {run['label']}"
    compare = f"{run['label']} vs {base['label']} บนชุด test แยกขาด (train → test)" if use_base else f"5 โมเดลบนชุด test แยกขาดของ {run['label']}"
    data_note = (f"100% Real SMS, ไม่ผ่านการจูน | {base['label']} N_test={n_test_b} vs {run['label']} N_test={n_test_r}"
                 if use_base else f"100% Real SMS, ไม่ผ่านการจูน | N_test={n_test_r}")

    fig.tight_layout(rect=[0, 0, 1, 0.72])
    apply_standard_header(fig, title, f"F1-Score, FP/FN และ Confusion Matrix ของชุด {FEAT_LABEL[primary_feat]}",
                          compare, data_note, top_margin=0.67)
    path = save_chart(fig, charts_dir, fname)
    return {
        "key": "holdout_cm",
        "title": "3. ผล Hold-out Test และ Confusion Matrix",
        "filename": fname,
        "path": str(path),
        "caption": f"ขวา: Confusion Matrix ของโมเดลอันดับ 1 บน Hold-out ({best_model}: FP={cm[0,1]}, FN={cm[1,0]})",
    }


def chart_4_calibration_risk(run: dict, base: dict | None,
                             charts_dir: Path, prefix: str) -> dict[str, str] | None:
    """Chart 4: Reliability / Calibration Curve + 3-Color Risk Bands (0.20 / 0.80)."""
    if run["cal_bins"] is None or run["risk_levels"] is None:
        return None
    use_base = bool(base and base["cal_bins"] is not None and base["risk_levels"] is not None)
    fname = f"{prefix}__calibration_and_risk_bands.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.65))

    # Best combined model Brier score label
    def best_both_info(bundle: dict) -> tuple[str, float]:
        sub = bundle["ex_summary"][bundle["ex_summary"].feat == "both"].sort_values("f1_mean", ascending=False).iloc[0]
        return str(sub["model"]), float(sub["brier_mean"])

    bm_r, br_r = best_both_info(run)
    mids = np.linspace(0.05, 0.95, len(run["cal_bins"]))
    ax1.plot([0, 1], [0, 1], ls="--", color="#94A3B8", lw=1.4, label="Ideal Calibration (y = x)")
    if use_base:
        bm_b, br_b = best_both_info(base)
        mids_b = np.linspace(0.05, 0.95, len(base["cal_bins"]))
        ax1.plot(mids_b, base["cal_bins"]["mean"].values, marker="o", lw=2.0, color=BASE_COL,
                 label=f"{base['label']} ({bm_b}, Brier={br_b:.4f})")
    ax1.plot(mids, run["cal_bins"]["mean"].values, marker="s", lw=2.4, color=RUN_COL,
             label=f"{run['label']} ({bm_r}, Brier={br_r:.4f})")
    ax1.set_xlabel("ค่าความน่าจะเป็นที่โมเดลทำนาย P(Scam)", fontweight="bold", color=SLATE)
    ax1.set_ylabel("สัดส่วน Scam จริงในแต่ละช่วง", fontweight="bold", color=SLATE)
    ax1.set_title("Reliability / Calibration Curve", fontweight="bold", color=NAVY, pad=10)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG_SOFT, edgecolor=BORDER, fontsize=8.6)

    # Panel 2: 3-color risk bands (<0.20 / 0.20-0.80 / >=0.80)
    def pick_band(df_risk: pd.DataFrame):
        m = df_risk[(np.isclose(df_risk.green_below, 0.2)) & (np.isclose(df_risk.red_from, 0.8))]
        return m.iloc[0] if len(m) else df_risk.iloc[0]

    rr = pick_band(run["risk_levels"])
    gl, rh = int(rr.green_below * 100), int(rr.red_from * 100)
    zones = [f"โซนเขียว\n(< {gl}%)\nยิ่งต่ำยิ่งดี", f"โซนเหลือง\n({gl}%–{rh}%)\nก้ำกึ่ง ~50%", f"โซนแดง\n(≥ {rh}%)\nยิ่งสูงยิ่งดี"]
    zr = [float(rr.green_scam_pct), float(rr.yellow_scam_pct), float(rr.red_scam_pct)]
    nr = [int(rr.green_n), int(rr.yellow_n), int(rr.red_n)]
    zcols = [UP_COL, AMBER, DN_COL]
    xz = np.arange(3)

    if use_base:
        rb = pick_band(base["risk_levels"])
        zb = [float(rb.green_scam_pct), float(rb.yellow_scam_pct), float(rb.red_scam_pct)]
        nb = [int(rb.green_n), int(rb.yellow_n), int(rb.red_n)]
        w = 0.36
        ax2.bar(xz - w / 2, zb, w, color=BASE_COL, alpha=0.85, label=f"{base['label']} (baseline)")
        ax2.bar(xz + w / 2, zr, w, color=zcols, label=f"{run['label']} (เขียว/เหลือง/แดง)")
        for i in range(3):
            ax2.text(xz[i] - w / 2, zb[i] + 1.8, f"{zb[i]:.1f}%\n(n={nb[i]})",
                     ha="center", va="bottom", fontsize=8.0, color=SLATE)
            ax2.text(xz[i] + w / 2, zr[i] + 1.8, f"{zr[i]:.1f}%\n(n={nr[i]})",
                     ha="center", va="bottom", fontsize=8.2, color=zcols[i], fontweight="bold")
        ax2.legend(loc="upper left", frameon=True, facecolor=BG_SOFT, edgecolor=BORDER, fontsize=8.6)
    else:
        ax2.bar(xz, zr, 0.52, color=zcols)
        for i in range(3):
            ax2.text(xz[i], zr[i] + 2.0, f"{zr[i]:.1f}%\n(n={nr[i]})",
                     ha="center", va="bottom", fontsize=8.6, color=zcols[i], fontweight="bold")

    ax2.set_xticks(xz)
    ax2.set_xticklabels(zones, fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("สัดส่วนข้อความ Scam จริง (%)", fontweight="bold", color=SLATE)
    ax2.set_title(f"เกณฑ์ความเสี่ยง 3 สี ({rr.green_below:.2f} / {rr.red_from:.2f})", fontweight="bold", color=NAVY, pad=10)
    ax2.xaxis.grid(False)

    title = f"4. ความน่าเชื่อถือของ % ความเสี่ยง (Calibration & เกณฑ์ 3 สี) — {run['label']}"
    compare = f"{run['label']} ({bm_r}) vs {base['label']} (baseline) เทียบเส้น Ideal (y = x)" if use_base else f"{run['label']} ({bm_r}) เทียบเส้น Ideal (y = x)"
    data_note = f"scope=real_only, Out-of-Fold Probability เฉลี่ย 3 seeds (Best Combined) | N_real={fmt_n(run['dataset']['n_real'])}"

    fig.tight_layout(rect=[0, 0, 1, 0.74])
    apply_standard_header(fig, title, "ความตรงของค่า % P(Scam) และสัดส่วน Scam จริงในแต่ละระดับสี",
                          compare, data_note, top_margin=0.70)
    path = save_chart(fig, charts_dir, fname)
    return {
        "key": "calibration_risk",
        "title": "4. Calibration และเกณฑ์ความเสี่ยง 3 สี",
        "filename": fname,
        "path": str(path),
        "caption": f"โซนเขียว (<{gl}%) มี Scam จริง {zr[0]:.1f}% (n={nr[0]}) · โซนแดง (≥{rh}%) มี Scam จริง {zr[2]:.1f}% (n={nr[2]})",
    }


def chart_5_per_source(run: dict, base: dict | None,
                       charts_dir: Path, prefix: str) -> dict[str, str] | None:
    """Chart 5 (optional): Accuracy broken down by SMS data source."""
    if run["per_src_ex"] is not None:
        df_r = run["per_src_ex"].rename(columns={"acc": "accuracy"}).copy()
        src_mode = "3-Seed OOF (Best Combined)"
    elif run["per_src_cv"] is not None:
        df_r = run["per_src_cv"].copy()
        df_r = df_r[df_r["source_type"] != "augmented_no_source"]
        src_mode = "5-Fold OOF (Best Combined)"
    else:
        return None

    df_b = None
    if base:
        if base["per_src_ex"] is not None and run["per_src_ex"] is not None:
            df_b = base["per_src_ex"].rename(columns={"acc": "accuracy"}).copy()
        elif base["per_src_cv"] is not None:
            df_b = base["per_src_cv"].copy()
            df_b = df_b[df_b["source_type"] != "augmented_no_source"]

    fname = f"{prefix}__per_source_accuracy.png"
    df_r = df_r.sort_values("accuracy", ascending=True)
    sources = list(df_r["source_type"])
    r_acc = dict(zip(df_r["source_type"], df_r["accuracy"] * 100))
    r_n = dict(zip(df_r["source_type"], df_r["n"].astype(int)))
    b_acc = dict(zip(df_b["source_type"], df_b["accuracy"] * 100)) if df_b is not None else {}
    b_n = dict(zip(df_b["source_type"], df_b["n"].astype(int))) if df_b is not None else {}

    fig, ax = plt.subplots(figsize=(10.6, 4.3))
    x = np.arange(len(sources))
    w = 0.36
    all_vals = list(r_acc.values()) + [b_acc[s] for s in sources if s in b_acc]
    ymin = max(60.0, np.floor((min(all_vals) - 4.0) / 2.0) * 2.0)
    ymax = min(101.5, np.ceil((max(all_vals) + 2.2) / 1.0) * 1.0)

    xlabels = []
    added_b_leg = False
    for i, s in enumerate(sources):
        if s in b_acc:
            ax.bar(x[i] - w / 2, b_acc[s], w, color=BASE_COL,
                   label=f"{base['label']} (baseline)" if not added_b_leg else "")
            added_b_leg = True
            ax.text(x[i] - w / 2, b_acc[s] + (ymax - ymin) * 0.02, f"{b_acc[s]:.2f}%",
                    ha="center", va="bottom", fontsize=8.4, color=SLATE)
            ax.bar(x[i] + w / 2, r_acc[s], w, color=RUN_COL,
                   label=f"{run['label']} (ปัจจุบัน)" if i == 0 else "")
            d = r_acc[s] - b_acc[s]
            ax.text(x[i] + w / 2, r_acc[s] + (ymax - ymin) * 0.02, f"{r_acc[s]:.2f}%\n({d:+.2f}%)",
                    ha="center", va="bottom", fontsize=8.3,
                    color=UP_COL if d >= 0 else DN_COL, fontweight="bold")
            xlabels.append(f"{s}\n(n: {b_n[s]} → {r_n[s]})")
        else:
            ax.bar(x[i], r_acc[s], w * 1.15, color=RUN_COL,
                   label=f"{run['label']} (ปัจจุบัน)" if i == 0 else "")
            ax.text(x[i], r_acc[s] + (ymax - ymin) * 0.02, f"{r_acc[s]:.2f}%\n(ใหม่)" if df_b is not None else f"{r_acc[s]:.2f}%",
                    ha="center", va="bottom", fontsize=8.4, color=RUN_DARK, fontweight="bold")
            xlabels.append(f"{s}\n(n={r_n[s]})")

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.4, fontweight="bold", color=NAVY)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Accuracy (%)", fontweight="bold", color=SLATE)
    ax.legend(loc="lower right", frameon=True, facecolor=BG_SOFT, edgecolor=BORDER, fontsize=8.8)
    ax.xaxis.grid(False)

    title = f"5. ความแม่นยำรายแหล่งที่มาของข้อมูล — {run['label']}"
    compare = f"{run['label']} vs {base['label']} (เรียงจากแหล่งที่ยากที่สุดไปง่ายที่สุด)" if df_b is not None else f"แต่ละแหล่งข้อมูลจริงใน {run['label']}"
    data_note = f"scope=real_only, {src_mode} | รวม {sum(r_n.values()):,} แถว"

    fig.tight_layout(rect=[0, 0, 1, 0.76])
    apply_standard_header(fig, title, "Accuracy (%) แยกตาม source_type เพื่อหาแหล่งข้อมูลจุดอ่อน",
                          compare, data_note, top_margin=0.74)
    path = save_chart(fig, charts_dir, fname)
    return {
        "key": "per_source",
        "title": "5. ความแม่นยำรายแหล่งข้อมูล",
        "filename": fname,
        "path": str(path),
        "caption": f"แหล่งที่ท้าทายที่สุด: {sources[0]} ({r_acc[sources[0]]:.2f}%) · สูงสุด: {sources[-1]} ({r_acc[sources[-1]]:.2f}%)",
    }


# ---------------------------------------------------------------------------
# Machine-readable summary.json & 3-line auto-summary
# ---------------------------------------------------------------------------
def build_summary_payload(run: dict, base: dict | None, feats: list[str],
                          scope: str, charts_meta: list[dict]) -> dict[str, Any]:
    rows = []
    for fset in feats:
        sr_cv = run["cv_summary"][(run["cv_summary"].scope == scope) & (run["cv_summary"].feat_set == fset)].set_index("model")
        sb_cv = base["cv_summary"][(base["cv_summary"].scope == scope) & (base["cv_summary"].feat_set == fset)].set_index("model") if base else None
        fkey = FEAT_CV_TO_EX[fset]
        sr_ex = run["ex_summary"][run["ex_summary"].feat == fkey].set_index("model") if run["has_extra"] else None
        sb_ex = base["ex_summary"][base["ex_summary"].feat == fkey].set_index("model") if (base and base["has_extra"]) else None
        sr_ho = run["holdout"][run["holdout"].feat_set == fset].set_index("model") if run["holdout"] is not None else None
        sb_ho = base["holdout"][base["holdout"].feat_set == fset].set_index("model") if (base and base["holdout"] is not None) else None

        for m in sr_cv.sort_values("f1_mean", ascending=False).index:
            item: dict[str, Any] = {
                "feat_set": fset,
                "model": m,
                "cv5_acc": round(float(sr_cv.loc[m, "accuracy_mean"]), 4),
                "cv5_prec": round(float(sr_cv.loc[m, "precision_mean"]), 4),
                "cv5_rec": round(float(sr_cv.loc[m, "recall_mean"]), 4),
                "cv5_f1": round(float(sr_cv.loc[m, "f1_mean"]), 4),
                "cv5_f1_std": round(float(sr_cv.loc[m, "f1_std"]), 4),
                "base_cv5_f1": round(float(sb_cv.loc[m, "f1_mean"]), 4) if (sb_cv is not None and m in sb_cv.index) else None,
                "delta_cv5_f1": round(float(sr_cv.loc[m, "f1_mean"] - sb_cv.loc[m, "f1_mean"]), 4) if (sb_cv is not None and m in sb_cv.index) else None,
            }
            if sr_ex is not None and m in sr_ex.index:
                item.update(
                    ex3_f1=round(float(sr_ex.loc[m, "f1_mean"]), 4),
                    ex3_f1_std=round(float(sr_ex.loc[m, "f1_std"]), 4),
                    ex3_auc=round(float(sr_ex.loc[m, "auc_mean"]), 4),
                    ex3_brier=round(float(sr_ex.loc[m, "brier_mean"]), 4),
                    delta_ex3_f1=round(float(sr_ex.loc[m, "f1_mean"] - sb_ex.loc[m, "f1_mean"]), 4) if (sb_ex is not None and m in sb_ex.index) else None,
                    delta_ex3_auc=round(float(sr_ex.loc[m, "auc_mean"] - sb_ex.loc[m, "auc_mean"]), 4) if (sb_ex is not None and m in sb_ex.index) else None,
                    delta_ex3_brier=round(float(sr_ex.loc[m, "brier_mean"] - sb_ex.loc[m, "brier_mean"]), 4) if (sb_ex is not None and m in sb_ex.index) else None,
                )
            if sr_ho is not None and m in sr_ho.index:
                item.update(
                    ho_f1=round(float(sr_ho.loc[m, "f1"]), 4),
                    ho_acc=round(float(sr_ho.loc[m, "accuracy"]), 4),
                    ho_fp=int(sr_ho.loc[m, "FP"]),
                    ho_fn=int(sr_ho.loc[m, "FN"]),
                    delta_ho_f1=round(float(sr_ho.loc[m, "f1"] - sb_ho.loc[m, "f1"]), 4) if (sb_ho is not None and m in sb_ho.index) else None,
                )
            rows.append(item)

    # Generate 3 concise automated summary bullets
    bullets = []
    if base:
        cv_pairs = [r for r in rows if r["delta_cv5_f1"] is not None]
        cv_wins = sum(r["delta_cv5_f1"] > 0 for r in cv_pairs)
        parts = [f"5-Fold F1 ชนะ {cv_wins}/{len(cv_pairs)}"]
        ex_pairs = [r for r in rows if r.get("delta_ex3_f1") is not None]
        if ex_pairs:
            parts.append(f"3-Seed F1 ชนะ {sum(r['delta_ex3_f1'] > 0 for r in ex_pairs)}/{len(ex_pairs)}")
            parts.append(f"AUC ดีขึ้น {sum(r['delta_ex3_auc'] > 0 for r in ex_pairs)}/{len(ex_pairs)}")
            parts.append(f"Brier ดีขึ้น {sum(r['delta_ex3_brier'] < 0 for r in ex_pairs)}/{len(ex_pairs)}")
        ho_pairs = [r for r in rows if r.get("delta_ho_f1") is not None]
        if ho_pairs:
            parts.append(f"Hold-out ชนะ {sum(r['delta_ho_f1'] > 0 for r in ho_pairs)}/{len(ho_pairs)}")
        bullets.append({
            "tag": "ภาพรวมเทียบ Baseline",
            "tone": "good" if cv_wins >= len(cv_pairs) * 0.6 else "warn",
            "text": f"{run['label']} เทียบ {base['label']}: " + " · ".join(parts),
        })
    else:
        bullets.append({
            "tag": "ภาพรวม Run",
            "tone": "neutral",
            "text": f"{run['label']} ไม่มี baseline ให้เทียบ · ประเมิน {len(rows)} คู่โมเดล×ฟีเจอร์ บน {scope} (N_real={fmt_n(run['dataset']['n_real'])})",
        })

    # Recommended model
    primary_rows = [r for r in rows if r["feat_set"] == ("combined" if "combined" in feats else feats[0])]
    best_cv = max(primary_rows, key=lambda r: r["cv5_f1"])
    most_stable = min(primary_rows, key=lambda r: r["cv5_f1_std"])
    rec_extra = []
    if "ex3_brier" in best_cv:
        rec_extra.append(f"Brier {best_cv['ex3_brier']:.4f}")
    if "ex3_auc" in best_cv:
        rec_extra.append(f"AUC {best_cv['ex3_auc']:.4f}")
    rec_text = (f"โมเดลแนะนำ ({FEAT_SHORT[best_cv['feat_set']]}): {best_cv['model']} "
                f"(5-Fold F1 = {best_cv['cv5_f1']*100:.2f}% ± {best_cv['cv5_f1_std']*100:.2f}%"
                + (f", {', '.join(rec_extra)}" if rec_extra else "") + ")")
    if most_stable["model"] != best_cv["model"]:
        rec_text += f" · นิ่งสุด: {most_stable['model']} (SD ±{most_stable['cv5_f1_std']*100:.2f}%)"
    bullets.append({"tag": "โมเดลแนะนำ", "tone": "good", "text": rec_text})

    # Watch-out / drops
    drops = []
    if base:
        for r in rows:
            if r["delta_cv5_f1"] is not None and r["delta_cv5_f1"] < 0:
                drops.append(f"CV {FEAT_SHORT[r['feat_set']]}/{r['model']} ({r['delta_cv5_f1']*100:+.2f}%)")
            if r.get("delta_ho_f1") is not None and r["delta_ho_f1"] < 0:
                drops.append(f"Hold-out {FEAT_SHORT[r['feat_set']]}/{r['model']} ({r['delta_ho_f1']*100:+.2f}%)")
    weak_src = None
    if run["per_src_ex"] is not None and len(run["per_src_ex"]):
        ws = run["per_src_ex"].sort_values("acc").iloc[0]
        weak_src = f"{ws['source_type']} ({ws['acc']*100:.2f}%, n={int(ws['n'])})"
    watch_parts = []
    if drops:
        watch_parts.append("จุดที่ลดลง: " + ", ".join(drops[:4]))
    elif base:
        watch_parts.append("ไม่มีโมเดลใดที่ F1 ลดลงทั้งใน CV และ Hold-out")
    if weak_src:
        watch_parts.append(f"แหล่งข้อมูลที่แม่นต่ำสุด: {weak_src}")
    bullets.append({
        "tag": "จุดที่ต้องจับตา",
        "tone": "warn" if drops else "neutral",
        "text": " · ".join(watch_parts) if watch_parts else "ไม่พบความผิดปกติ",
    })

    # Optional tuned summary
    tuned_rows = []
    if run["has_tuned"]:
        tdf = run["tuned_df"]
        sub_t = tdf[(tdf.feat_set.isin(feats)) & (tdf.setting == "tuned_refit_trainval_to_test")]
        for _, r in sub_t.sort_values(["feat_set", "f1"], ascending=[True, False]).iterrows():
            tuned_rows.append({
                "feat_set": r["feat_set"],
                "model": r["model"],
                "f1": round(float(r["f1"]), 4),
                "accuracy": round(float(r["accuracy"]), 4),
                "auc": round(float(r["auc"]), 4),
                "brier": round(float(r["brier"]), 4),
                "fp": int(r["FP"]),
                "fn": int(r["FN"]),
            })

    return {
        "schema_version": "1.0",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "run": run["name"],
        "baseline": base["name"] if base else None,
        "scope": scope,
        "feature_sets": feats,
        "dataset": run["dataset"],
        "baseline_dataset": base["dataset"] if base else None,
        "auto_summary": bullets,
        "leaderboard": rows,
        "val_tuned_refit": tuned_rows,
        "charts": [{"key": c["key"], "title": c["title"], "filename": c["filename"]} for c in charts_meta],
    }


# ---------------------------------------------------------------------------
# HTML + PDF Rendering (Fixed 1-page / clean print template)
# ---------------------------------------------------------------------------
def b64_img(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def delta_badge(val: float | None, is_pct: bool = True, lower_better: bool = False) -> str:
    if val is None:
        return ""
    good = (val < 0) if lower_better else (val >= 0)
    cls = "b-up" if good else "b-dn"
    txt = f"{val*100:+.2f}%" if is_pct else f"{val:+.4f}"
    return f'<span class="{cls}">{txt}</span>'


def render_html(payload: dict[str, Any], run: dict, base: dict | None,
                charts_meta: list[dict], cmd_str: str) -> str:
    ds = run["dataset"]
    bds = base["dataset"] if base else None
    feats = payload["feature_sets"]
    mode_lbl = "Combined เท่านั้น (ค่าเริ่มต้น)" if feats == ["combined"] else "ครบ 3 ชุดฟีเจอร์ (TF-IDF / Combined / HF 25)"
    bal_badge = "50/50 Balanced" if ds.get("is_balanced_50_50") else f"Scam {ds.get('scam_pct', '—')}%"

    # Split pills
    sp_parts = []
    for sp in ("train", "val", "test"):
        if sp in ds.get("splits", {}):
            s = ds["splits"][sp]
            sp_parts.append(f"{sp} {s['n']:,} ({s['normal']}:{s['scam']})")
    split_txt = " · ".join(sp_parts) if sp_parts else "—"

    # Auto summary cards
    sum_html = []
    for b in payload["auto_summary"]:
        tone_cls = {"good": "sum-good", "warn": "sum-warn", "neutral": "sum-info"}[b["tone"]]
        sum_html.append(
            f'<div class="sum-item {tone_cls}">'
            f'<div class="sum-tag">{html_lib.escape(b["tag"])}</div>'
            f'<div class="sum-txt">{html_lib.escape(b["text"])}</div>'
            f'</div>'
        )

    # Leaderboard table rows
    has_ex = run["has_extra"]
    has_ho = run["holdout"] is not None
    lb_rows = []
    for fset in feats:
        grp = [r for r in payload["leaderboard"] if r["feat_set"] == fset]
        for idx, r in enumerate(grp):
            top_cls = ' class="row-best"' if idx == 0 else ""
            feat_cell = f'<td class="muted">{FEAT_SHORT[fset]}</td>' if len(feats) > 1 else ""
            ex_cells = ""
            if has_ex:
                ex_cells = (
                    f'<td class="num">{r["ex3_f1"]*100:.2f}% {delta_badge(r.get("delta_ex3_f1"))}</td>'
                    f'<td class="num">{r["ex3_auc"]:.4f} {delta_badge(r.get("delta_ex3_auc"), is_pct=False)}</td>'
                    f'<td class="num">{r["ex3_brier"]:.4f} {delta_badge(r.get("delta_ex3_brier"), is_pct=False, lower_better=True)}</td>'
                )
            ho_cell = ""
            if has_ho:
                ho_cell = (
                    f'<td class="num">{r["ho_f1"]*100:.2f}% {delta_badge(r.get("delta_ho_f1"))} '
                    f'<span class="sub-fp">({r["ho_fp"]}/{r["ho_fn"]})</span></td>'
                )
            lb_rows.append(
                f"<tr{top_cls}>"
                f"{feat_cell}"
                f'<td class="col-m">{html_lib.escape(r["model"])}{" ★" if idx == 0 else ""}</td>'
                f'<td class="num">{r["cv5_acc"]*100:.2f}%</td>'
                f'<td class="num strong teal">{r["cv5_f1"]*100:.2f}% ± {r["cv5_f1_std"]*100:.2f}% {delta_badge(r.get("delta_cv5_f1"))}</td>'
                f"{ex_cells}{ho_cell}"
                f"</tr>"
            )

    # Optional val_tuned section
    tuned_section = ""
    if payload["val_tuned_refit"]:
        trows = []
        for idx, tr in enumerate(payload["val_tuned_refit"]):
            trows.append(
                f'<tr{" class=row-best" if idx == 0 else ""}>'
                f'<td>{FEAT_SHORT[tr["feat_set"]]}</td>'
                f'<td class="col-m">{html_lib.escape(tr["model"])}</td>'
                f'<td class="num strong teal">{tr["f1"]*100:.2f}%</td>'
                f'<td class="num">{tr["accuracy"]*100:.2f}%</td>'
                f'<td class="num">{tr["auc"]:.4f}</td>'
                f'<td class="num">{tr["brier"]:.4f}</td>'
                f'<td class="num">{tr["fp"]} / {tr["fn"]}</td>'
                f"</tr>"
            )
        tuned_section = f"""
        <section class="panel avoid-break">
          <div class="sec-hdr">
            <h2>A2. ผลสอบ Test หลังจูน Hyperparameter บน <code>val</code> (Refit <code>train+val → test</code>)</h2>
            <span class="sec-meta">จาก val_tuned/test_final_comparison.csv</span>
          </div>
          <table class="data">
            <thead>
              <tr>
                <th>ชุดฟีเจอร์</th><th>โมเดล</th><th class="num">Refit F1</th><th class="num">Acc</th>
                <th class="num">ROC-AUC</th><th class="num">Brier ↓</th><th class="num">FP / FN</th>
              </tr>
            </thead>
            <tbody>{"".join(trows)}</tbody>
          </table>
        </section>"""

    # Dataset diff KPI row
    def kpi_delta(cur: int | None, prev: int | None) -> str:
        if cur is None or prev is None:
            return ""
        d = cur - prev
        col = "var(--green)" if d >= 0 else "var(--slate)"
        return f' <small style="color:{col};">({d:+,})</small>'

    # Charts grid
    chart_cards = []
    for c in charts_meta:
        uri = b64_img(c["path"])
        chart_cards.append(f"""
        <figure class="chart-card avoid-break">
          <div class="chart-top">
            <span class="chart-title">{html_lib.escape(c["title"])}</span>
            <code class="chart-file">{html_lib.escape(c["filename"])}</code>
          </div>
          <img src="{uri}" alt="{html_lib.escape(c['title'])}" />
          <figcaption>{html_lib.escape(c["caption"])}</figcaption>
        </figure>""")

    base_txt = f"{base['label']} ({fmt_n(bds['n_total'])} แถว, Real {fmt_n(bds['n_real'])})" if (base and bds) else "ไม่มี (Single-run)"

    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SATI Report — {html_lib.escape(run['label'])}{f" vs {html_lib.escape(base['label'])}" if base else ""}</title>
<style>
  :root {{
    --navy: #0F172A; --navy-2: #1E293B; --teal: #0D9488; --teal-dark: #0F766E;
    --teal-soft: #F0FDFA; --teal-bd: #99F6E4; --slate: #475569; --muted: #64748B;
    --border: #CBD5E1; --line: #E2E8F0; --bg: #F1F5F9; --white: #FFFFFF;
    --green: #15803D; --green-soft: #DCFCE7; --red: #B91C1C; --red-soft: #FEE2E2;
    --amber: #B45309; --amber-soft: #FEF3C7;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Leelawadee UI", "Tahoma", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--navy); line-height: 1.45;
    padding: 20px; -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .page {{
    max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px;
  }}
  .hero {{
    background: linear-gradient(125deg, #0F172A 0%, #134E4A 100%);
    color: var(--white); border-radius: 12px; padding: 20px 26px;
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 14px; align-items: flex-end;
  }}
  .eyebrow {{
    font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
    color: #5EEAD4; margin-bottom: 4px;
  }}
  .hero h1 {{ font-size: 25px; font-weight: 700; line-height: 1.2; }}
  .hero-sub {{ font-size: 12.5px; color: #CBD5E1; margin-top: 5px; }}
  .hero-badges {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .pill {{
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22);
    color: #F8FAFC; font-size: 11.5px; font-weight: 700; padding: 4px 11px; border-radius: 999px;
  }}
  .pill-teal {{ background: rgba(45,212,191,0.2); border-color: #5EEAD4; color: #CCFBF1; }}
  .print-btn {{
    background: #14B8A6; color: #042F2E; border: none; padding: 6px 13px; border-radius: 7px;
    font-size: 12px; font-weight: 700; cursor: pointer; font-family: inherit;
  }}
  .print-btn:hover {{ background: #2DD4BF; }}

  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .kpi {{
    background: var(--white); border: 1px solid var(--line); border-top: 3px solid var(--teal);
    border-radius: 9px; padding: 11px 14px;
  }}
  .kpi .k-lbl {{ font-size: 11px; color: var(--muted); font-weight: 700; }}
  .kpi .k-val {{ font-size: 20px; font-weight: 700; color: var(--navy); margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .kpi .k-val small {{ font-size: 12px; font-weight: 700; }}
  .kpi .k-sub {{ font-size: 11px; color: var(--slate); margin-top: 2px; }}

  .sum-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .sum-item {{
    background: var(--white); border: 1px solid var(--line); border-radius: 9px; padding: 10px 13px;
    border-left: 4px solid var(--navy);
  }}
  .sum-good {{ background: var(--teal-soft); border-color: var(--teal-bd); border-left-color: var(--teal); }}
  .sum-warn {{ background: var(--amber-soft); border-color: #FDE68A; border-left-color: var(--amber); }}
  .sum-info {{ background: #F8FAFC; border-color: var(--border); border-left-color: var(--slate); }}
  .sum-tag {{ font-size: 10.8px; font-weight: 700; text-transform: uppercase; color: var(--navy); margin-bottom: 2px; }}
  .sum-txt {{ font-size: 12px; color: var(--navy-2); line-height: 1.42; }}

  .panel {{
    background: var(--white); border: 1px solid var(--line); border-radius: 10px; padding: 14px 18px;
  }}
  .sec-hdr {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    gap: 8px; margin-bottom: 10px; padding-bottom: 6px; border-bottom: 1px solid var(--line);
  }}
  .sec-hdr h2 {{ font-size: 15px; font-weight: 700; color: var(--navy); }}
  .sec-meta {{ font-size: 11.2px; color: var(--muted); }}

  table.data {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  table.data th {{
    background: var(--navy-2); color: var(--white); font-weight: 700; text-align: left;
    padding: 7px 9px; font-size: 11.2px; white-space: nowrap;
  }}
  table.data th.num, table.data td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  table.data td {{ padding: 7px 9px; border-bottom: 1px solid var(--line); }}
  table.data tr:last-child td {{ border-bottom: none; }}
  table.data tr.row-best td {{ background: #F0FDFA; }}
  td.col-m {{ font-weight: 700; }}
  td.muted {{ color: var(--muted); }}
  td.strong {{ font-weight: 700; }}
  td.teal {{ color: var(--teal-dark); }}
  .sub-fp {{ font-size: 10.5px; color: var(--muted); }}

  .b-up, .b-dn {{
    display: inline-block; font-size: 10.2px; font-weight: 700; padding: 1px 5px;
    border-radius: 999px; margin-left: 3px;
  }}
  .b-up {{ background: var(--green-soft); color: var(--green); }}
  .b-dn {{ background: var(--red-soft); color: var(--red); }}

  .charts-stack {{ display: flex; flex-direction: column; gap: 12px; }}
  .chart-card {{
    background: var(--white); border: 1px solid var(--line); border-radius: 10px;
    padding: 11px 14px;
  }}
  .chart-top {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 6px; margin-bottom: 6px;
  }}
  .chart-title {{ font-size: 13px; font-weight: 700; color: var(--navy); }}
  .chart-file {{
    font-size: 10.6px; color: var(--muted); background: #F1F5F9; padding: 2px 7px; border-radius: 5px;
  }}
  .chart-card img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
  .chart-card figcaption {{ font-size: 11.2px; color: var(--slate); margin-top: 6px; }}

  .ftr {{
    background: var(--white); border: 1px solid var(--line); border-radius: 9px;
    padding: 10px 16px; font-size: 11px; color: var(--muted);
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
  }}
  code {{ font-family: Consolas, "Courier New", monospace; font-size: 0.92em; }}

  .avoid-break {{ break-inside: avoid; page-break-inside: avoid; }}

  @media screen and (max-width: 820px) {{
    .kpi-row, .sum-grid {{ grid-template-columns: 1fr 1fr; }}
    .panel {{ overflow-x: auto; }}
  }}
  @page {{
    size: A4 portrait;
    margin: 7mm 7mm 8mm 7mm;
  }}
  @media print {{
    body {{ background: white; padding: 0; }}
    .page {{ max-width: 100%; gap: 7px; }}
    .print-btn {{ display: none !important; }}
    .hero {{ padding: 12px 16px; border-radius: 8px; gap: 8px; }}
    .hero h1 {{ font-size: 18px; }}
    .hero-sub {{ font-size: 10px; }}
    .pill {{ font-size: 9.5px; padding: 3px 8px; }}
    .kpi-row {{ grid-template-columns: repeat(4, 1fr) !important; gap: 7px; }}
    .kpi {{ padding: 8px 10px; }}
    .kpi .k-lbl {{ font-size: 9.2px; }}
    .kpi .k-val {{ font-size: 14.5px; }}
    .kpi .k-sub {{ font-size: 8.8px; }}
    .sum-grid {{ grid-template-columns: repeat(3, 1fr) !important; gap: 7px; }}
    .sum-item {{ padding: 7px 10px; }}
    .sum-tag {{ font-size: 8.8px; }}
    .sum-txt {{ font-size: 9.4px; line-height: 1.35; }}
    .panel {{ padding: 10px 12px; overflow: visible !important; }}
    .sec-hdr h2 {{ font-size: 12.2px; }}
    .sec-meta {{ font-size: 9.0px; }}
    table.data {{ font-size: 8.8px; }}
    table.data th {{ font-size: 8.5px; padding: 4.5px 5px; }}
    table.data td {{ padding: 4.5px 5px; }}
    .b-up, .b-dn {{ font-size: 8.0px; padding: 0.5px 4px; margin-left: 2px; }}
    .sub-fp {{ font-size: 8.0px; }}
    .charts-stack {{ gap: 8px; }}
    .chart-card {{ padding: 7px 10px; }}
    .chart-title {{ font-size: 10.6px; }}
    .chart-file {{ font-size: 8.6px; }}
    .chart-card img {{ max-height: 82mm; width: auto; max-width: 100%; object-fit: contain; margin: 0 auto; }}
    .chart-card figcaption {{ font-size: 8.8px; margin-top: 3px; }}
    .ftr {{ font-size: 8.6px; padding: 6px 10px; }}
  }}
</style>
</head>
<body>
<div class="page">

  <!-- HEADER -->
  <header class="hero avoid-break">
    <div>
      <div class="eyebrow">SATI (สติ) · Standardized Model Evaluation Report · Template v1.0</div>
      <h1>{html_lib.escape(run['label'])}{f" vs {html_lib.escape(base['label'])}" if base else ""} — รายงานผลประเมินโมเดล</h1>
      <div class="hero-sub">
        Dataset: <code>{html_lib.escape(str(ds.get('file') or run['name']))}</code> &nbsp;|&nbsp;
        Baseline: <strong>{html_lib.escape(base_txt)}</strong> &nbsp;|&nbsp;
        Split: {html_lib.escape(split_txt)}
      </div>
    </div>
    <div class="hero-badges">
      <span class="pill pill-teal">{html_lib.escape(bal_badge)}</span>
      <span class="pill">{html_lib.escape(mode_lbl)}</span>
      <span class="pill">scope: {html_lib.escape(payload['scope'])}</span>
      <button class="print-btn" onclick="window.print()">พิมพ์ / PDF</button>
    </div>
  </header>

  <!-- KPI ROW -->
  <section class="kpi-row avoid-break">
    <div class="kpi">
      <div class="k-lbl">จำนวนข้อความทั้งหมด</div>
      <div class="k-val">{fmt_n(ds.get('n_total'))}{kpi_delta(ds.get('n_total'), bds.get('n_total') if bds else None)}</div>
      <div class="k-sub">Normal {fmt_n(ds.get('n_normal'))} / Scam {fmt_n(ds.get('n_scam'))} ({ds.get('scam_pct', '—')}%)</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">ข้อมูลจริงล้วน (Real SMS)</div>
      <div class="k-val">{fmt_n(ds.get('n_real'))}{kpi_delta(ds.get('n_real'), bds.get('n_real') if bds else None)}</div>
      <div class="k-sub">Augmented (train เท่านั้น): {fmt_n(ds.get('n_aug'))}</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">จำนวนกลุ่ม (group_id)</div>
      <div class="k-val">{fmt_n(ds.get('n_groups'))}{kpi_delta(ds.get('n_groups'), bds.get('n_groups') if bds else None)}</div>
      <div class="k-sub">Zero group leakage ข้าม fold/split</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">ฟีเจอร์ &amp; การแบ่ง Fold</div>
      <div class="k-val">{fmt_n(ds.get('n_tfidf'))} + {ds.get('n_hf', 25)}</div>
      <div class="k-sub">TF-IDF (newmm 1–2g) + HF · 5-Fold / 3-Seed</div>
    </div>
  </section>

  <!-- AUTO SUMMARY (3 LINES) -->
  <section class="sum-grid avoid-break">
    {"".join(sum_html)}
  </section>

  <!-- A. LEADERBOARD -->
  <section class="panel avoid-break">
    <div class="sec-hdr">
      <h2>A. ตารางผู้นำ (Leaderboard) — {html_lib.escape(FEAT_LABEL[feats[0]] if len(feats)==1 else 'ครบ 3 ชุดฟีเจอร์')}</h2>
      <span class="sec-meta">เรียงตาม 5-Fold CV F1 บน <code>{html_lib.escape(payload['scope'])}</code> · ★ = อันดับ 1 · (FP/FN) บน Hold-out</span>
    </div>
    <table class="data">
      <thead>
        <tr>
          {"<th>ฟีเจอร์</th>" if len(feats) > 1 else ""}
          <th>โมเดล</th>
          <th class="num">5-Fold Acc</th>
          <th class="num">5-Fold F1 ± SD</th>
          {('<th class="num">3-Seed F1</th><th class="num">ROC-AUC</th><th class="num">Brier ↓</th>') if has_ex else ''}
          {('<th class="num">Hold-out F1 (FP/FN)</th>') if has_ho else ''}
        </tr>
      </thead>
      <tbody>
        {"".join(lb_rows)}
      </tbody>
    </table>
  </section>

  {tuned_section}

  <!-- B. STANDARD CHARTS -->
  <section class="charts-stack">
    {"".join(chart_cards)}
  </section>

  <!-- FOOTER -->
  <footer class="ftr avoid-break">
    <span><strong>สร้างซ้ำด้วย:</strong> <code>{html_lib.escape(cmd_str)}</code></span>
    <span>สร้างเมื่อ {html_lib.escape(payload['generated_at'])} · สีมาตรฐาน: เทา=baseline, เขียวเทียล={html_lib.escape(run['label'])}</span>
  </footer>

</div>
</body>
</html>
"""


def export_pdf(html_path: Path, pdf_path: Path) -> str | None:
    browsers = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    browser = next((b for b in browsers if b.exists()), None)
    if not browser:
        return None
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if res.returncode == 0 and pdf_path.exists():
        return browser.name
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="SATI Standardized Evaluation Report Generator")
    ap.add_argument("--run", required=True, help="ชื่อโฟลเดอร์เวอร์ชันใน results/ เช่น ver4, ver3, ver2")
    ap.add_argument("--base", default="auto", help="baseline ที่เทียบ เช่น ver3 | auto (เวอร์ชันก่อนหน้า) | none")
    ap.add_argument("--all-feats", action="store_true", help="แสดงครบ 3 ชุดฟีเจอร์ (tfidf, combined, hf) แทน combined อย่างเดียว")
    ap.add_argument("--scope", default="real_only", choices=["real_only", "all"], help="ขอบเขตข้อมูลใน 5-Fold CV")
    ap.add_argument("--cv-dir", default="cv_5fold", help="ชื่อโฟลเดอร์ย่อยของ 5-Fold CV (เช่น cv_5fold หรือ cv_5fold_full)")
    ap.add_argument("--extra-dir", default="cv_3seeds_extra", help="ชื่อโฟลเดอร์ย่อยของ 3-Seed Extra")
    ap.add_argument("--tuned-dir", default="val_tuned", help="ชื่อโฟลเดอร์ย่อยของผลจูน val")
    ap.add_argument("--data", default=None, help="ระบุ path ไฟล์ CSV ของ dataset (ถ้าไม่ระบุจะหาให้อัตโนมัติ)")
    ap.add_argument("--out", default=None, help="โฟลเดอร์ปลายทาง (ค่าเริ่มต้น: results/<run>/report)")
    ap.add_argument("--no-pdf", action="store_true", help="ข้ามการ export เป็น PDF")
    args = ap.parse_args()

    run_bundle = load_run_bundle(
        args.run, cv_subdir=args.cv_dir, extra_subdir=args.extra_dir,
        tuned_subdir=args.tuned_dir, explicit_data=args.data,
    )

    base_name: str | None = None
    if args.base.lower() == "auto":
        base_name = auto_detect_baseline(args.run, cv_subdir=args.cv_dir)
    elif args.base.lower() != "none":
        base_name = args.base

    base_bundle = None
    if base_name:
        base_bundle = load_run_bundle(base_name, cv_subdir="cv_5fold")

    feats = ["tfidf", "combined", "hf"] if args.all_feats else ["combined"]
    out_dir = Path(args.out) if args.out else (RESULTS_ROOT / args.run / "report")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale PNGs in charts_dir so names never mix between runs/modes
    for old_png in charts_dir.glob("*.png"):
        old_png.unlink()

    prefix = f"{args.run}_vs_{base_name}" if base_name else args.run
    if args.all_feats:
        prefix += "__all"

    charts_meta = []
    c1 = chart_1_cv5_f1(run_bundle, base_bundle, feats, args.scope, charts_dir, prefix)
    charts_meta.append(c1)

    c2 = chart_2_dumbbell_3seeds(run_bundle, base_bundle, feats, charts_dir, prefix)
    if c2:
        charts_meta.append(c2)

    c3 = chart_3_holdout_and_cm(run_bundle, base_bundle, feats, charts_dir, prefix)
    if c3:
        charts_meta.append(c3)

    c4 = chart_4_calibration_risk(run_bundle, base_bundle, charts_dir, prefix)
    if c4:
        charts_meta.append(c4)

    c5 = chart_5_per_source(run_bundle, base_bundle, charts_dir, prefix)
    if c5:
        charts_meta.append(c5)

    payload = build_summary_payload(run_bundle, base_bundle, feats, args.scope, charts_meta)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd_parts = [f"python -X utf8 scripts/make_report.py --run {args.run}"]
    if base_name:
        cmd_parts.append(f"--base {base_name}")
    elif args.base.lower() == "none":
        cmd_parts.append("--base none")
    if args.all_feats:
        cmd_parts.append("--all-feats")
    if args.cv_dir != "cv_5fold":
        cmd_parts.append(f"--cv-dir {args.cv_dir}")
    cmd_str = " ".join(cmd_parts)

    html_path = out_dir / "report.html"
    html_path.write_text(render_html(payload, run_bundle, base_bundle, charts_meta, cmd_str), encoding="utf-8")

    pdf_path = out_dir / "report.pdf"
    used_browser = None if args.no_pdf else export_pdf(html_path, pdf_path)

    print("=" * 72)
    print(f"SATI STANDARD REPORT GENERATED: {args.run}" + (f" vs {base_name}" if base_name else " (single-run)"))
    print("=" * 72)
    print(f"  Feature sets : {', '.join(feats)} | scope={args.scope}")
    print(f"  HTML         : {html_path} ({html_path.stat().st_size:,} B)")
    if used_browser:
        print(f"  PDF          : {pdf_path} ({pdf_path.stat().st_size:,} B) via {used_browser}")
    else:
        print("  PDF          : skipped")
    print(f"  summary.json : {summary_path} ({summary_path.stat().st_size:,} B)")
    print(f"  Charts ({len(charts_meta)})   :")
    for c in charts_meta:
        print(f"    - charts/{c['filename']}")
    print("\nAuto-summary:")
    for b in payload["auto_summary"]:
        print(f"  [{b['tag']}] {b['text']}")


if __name__ == "__main__":
    main()
