#!/usr/bin/env python3
"""
SATI (ver.3) — Leak-Free Hyperparameter Tuning on `val` Split + Calibration + Single-Shot `test` Evaluation

Protocol (Zero Data Leakage):
  1. Split from `dataset/ver3/sati_dataset_ml_ready_v3.csv` (0 group_id overlap across splits):
       - train : 1,578 rows (789 Normal / 789 Scam; 872 real + 706 aug)
       - val   :   200 rows (100 Normal / 100 Scam; 100% real) -> Tuning + Thresholds
       - test  :   268 rows (134 Normal / 134 Scam; 100% real) -> Untouched final exam!
  2. TF-IDF (PyThaiNLP newmm 1-2gram) & Scalers are fit ONLY on `train` during tuning.
  3. Tunes all 6 models across all 3 feature sets (`tfidf`, `hf`, `combined`):
       - Logistic Regression, Multinomial NB, Linear SVM, Decision Tree, Random Forest, XGBoost
     Every grid includes the original default from `run_sati_cv.py` for exact before/after comparison.
  4. Selects best hyperparameters per (feat_set, model) strictly on `val` (F1, tie-break ROC-AUC, then Acc).
  5. Evaluates untouched `test` ONCE at the end:
       (a) Default (`train` -> `test`)
       (b) Tuned (`train` -> `test`)
       (c) Tuned Refit (`train + val` -> `test`)
  6. Fits probability calibration & evaluates 3-color risk bands (Green/Yellow/Red) on `val` -> verifies on `test`.

Outputs to `cv_results_v3_tuned/`:
  - val_tuning_all_trials.csv
  - val_best_params.csv / val_best_params.json
  - test_final_comparison.csv
  - val_vs_test_risk_bands.csv
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pythainlp.tokenize import word_tokenize
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
from run_sati_cv import prep

IDENT = lambda x: x


def tokenize_series(series: pd.Series) -> pd.Series:
    return series.map(
        lambda t: [w for w in word_tokenize(t, engine="newmm", keep_whitespace=False) if w.strip()]
    )


def build_feature_matrices(kind: str, feat_set: str, tr_df: pd.DataFrame, ev_df: pd.DataFrame, hf_cols: list):
    """Fit TF-IDF & Scaler STRICTLY on `tr_df`, transform both `tr_df` and `ev_df`."""
    parts_tr, parts_ev = [], []
    if feat_set in ("tfidf", "combined"):
        max_feat = 3000 if kind in ("dt", "rf", "xgb") else 20000
        vec = TfidfVectorizer(
            tokenizer=IDENT,
            preprocessor=IDENT,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_features=max_feat,
            sublinear_tf=True,
        ).fit(tr_df["toks"])
        parts_tr.append(vec.transform(tr_df["toks"]))
        parts_ev.append(vec.transform(ev_df["toks"]))

    if feat_set in ("hf", "combined"):
        htr = np.log1p(tr_df[hf_cols].values.astype(float))
        hev = np.log1p(ev_df[hf_cols].values.astype(float))
        scaler = MinMaxScaler() if kind == "nb" else StandardScaler()
        htr = scaler.fit_transform(htr)
        hev = scaler.transform(hev)
        if kind == "nb":
            htr = np.clip(htr, 0, None)
            hev = np.clip(hev, 0, None)
        parts_tr.append(csr_matrix(htr))
        parts_ev.append(csr_matrix(hev))

    Xtr = hstack(parts_tr).tocsr()
    Xev = hstack(parts_ev).tocsr()
    if kind == "xgb":
        Xtr = Xtr.astype(np.float32)
        Xev = Xev.astype(np.float32)
    return Xtr, Xev


def make_model(kind: str, params: dict):
    if kind == "lr":
        return LogisticRegression(max_iter=3000, random_state=42, **params)
    if kind == "nb":
        return MultinomialNB(**params)
    if kind == "svm":
        return LinearSVC(random_state=42, max_iter=5000, **params)
    if kind == "dt":
        return DecisionTreeClassifier(random_state=42, **params)
    if kind == "rf":
        return RandomForestClassifier(n_jobs=-1, random_state=42, **params)
    if kind == "xgb":
        return XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=42, verbosity=0, **params)
    raise ValueError(f"Unknown kind: {kind}")


def get_prob_and_pred(kind: str, model, Xev):
    pred = model.predict(Xev)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(Xev)[:, 1]
    else:
        # LinearSVC decision function -> sigmoid proxy for AUC ranking
        df_val = model.decision_function(Xev)
        prob = 1.0 / (1.0 + np.exp(-np.clip(df_val, -30, 30)))
    return pred, prob


def eval_scores(y_true, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return dict(
        accuracy=accuracy_score(y_true, pred),
        precision=precision_score(y_true, pred, zero_division=0),
        recall=recall_score(y_true, pred, zero_division=0),
        f1=f1_score(y_true, pred, zero_division=0),
        auc=roc_auc_score(y_true, prob),
        brier=brier_score_loss(y_true, prob),
        TN=int(tn),
        FP=int(fp),
        FN=int(fn),
        TP=int(tp),
    )


def expand_grid(grid_dict: dict):
    keys = list(grid_dict.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid_dict[k] for k in keys))]


# Hyperparameter search grids (each explicitly contains the `run_sati_cv.py` default!)
MODEL_SPECS = {
    "Logistic Regression": (
        "lr",
        {"C": 2.0, "class_weight": "balanced"},
        expand_grid({
            "C": [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            "class_weight": ["balanced", None],
        }),
    ),
    "Multinomial NB": (
        "nb",
        {"alpha": 0.3, "fit_prior": True},
        expand_grid({
            "alpha": [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0],
            "fit_prior": [True, False],
        }),
    ),
    "Linear SVM": (
        "svm",
        {"C": 0.5, "class_weight": "balanced", "loss": "squared_hinge"},
        expand_grid({
            "C": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0],
            "class_weight": ["balanced", None],
            "loss": ["squared_hinge", "hinge"],
        }),
    ),
    "Decision Tree": (
        "dt",
        {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1, "class_weight": "balanced"},
        expand_grid({
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 10, 20, 40],
            "min_samples_leaf": [1, 2, 4, 8],
            "class_weight": ["balanced"],
        }),
    ),
    "Random Forest": (
        "rf",
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced"},
        expand_grid({
            "n_estimators": [200, 400],
            "max_depth": [None, 20, 40],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
            "class_weight": ["balanced"],
        }),
    ),
    "XGBoost": (
        "xgb",
        {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 1.0},
        [
            {
                "n_estimators": ne,
                "max_depth": md,
                "learning_rate": lr,
                "subsample": sub,
                "colsample_bytree": col,
            }
            for ne in [150, 300, 500]
            for md in [3, 5, 6, 8]
            for lr in [0.05, 0.1, 0.2]
            for sub, col in [(0.8, 0.8), (1.0, 1.0)]
        ],
    ),
}


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/ver3/v3_ml.csv")
    ap.add_argument("--out", default="results/ver3/val_tuned")
    ap.add_argument("--report", action="store_true", help="สร้างรายงานมาตรฐาน (report.html/pdf + charts) ต่อท้ายทันที")
    ap.add_argument("--base", default="auto", help="baseline สำหรับ --report (เช่น ver3 | auto | none)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(args.data)
    df["text_prep"] = df["text_masked"].map(prep)
    df["toks"] = tokenize_series(df["text_prep"])
    hf_cols = [c for c in df.columns if c.startswith("hf_")]

    tr_df = df[df.split == "train"].reset_index(drop=True)
    va_df = df[df.split == "val"].reset_index(drop=True)
    te_df = df[df.split == "test"].reset_index(drop=True)
    trva_df = df[df.split.isin(["train", "val"])].reset_index(drop=True)

    # Zero-leakage sanity assertions
    assert not (set(tr_df.group_id) & set(va_df.group_id)), "group overlap train & val!"
    assert not (set(tr_df.group_id) & set(te_df.group_id)), "group overlap train & test!"
    assert not (set(va_df.group_id) & set(te_df.group_id)), "group overlap val & test!"

    y_tr = tr_df["label"].values
    y_va = va_df["label"].values
    y_te = te_df["label"].values
    y_trva = trva_df["label"].values

    print(f"Dataset: {args.data}")
    print(f"  train     : N={len(tr_df):4d} (Normal={(y_tr==0).sum()}, Scam={(y_tr==1).sum()})")
    print(f"  val       : N={len(va_df):4d} (Normal={(y_va==0).sum()}, Scam={(y_va==1).sum()})  <-- TUNING ONLY")
    print(f"  test      : N={len(te_df):4d} (Normal={(y_te==0).sum()}, Scam={(y_te==1).sum()})  <-- UNTOUCHED FINAL EXAM")
    print(f"  train+val : N={len(trva_df):4d} (Normal={(y_trva==0).sum()}, Scam={(y_trva==1).sum()})")
    print("=" * 88)

    all_trials = []
    best_summary = []
    best_params_json = {}
    test_rows = []

    feat_sets = ["tfidf", "hf", "combined"]

    # Pre-build feature matrices per (kind, feat_set) for speed & zero redundant vectorization
    for feat_set in feat_sets:
        print(f"\n>>> FEATURE SET: {feat_set.upper()}")
        mat_cache_tr_va = {}
        mat_cache_tr_te = {}
        mat_cache_trva_te = {}

        for model_name, (kind, default_params, grid) in MODEL_SPECS.items():
            # Cache key depends on vectorizer/scaler regime
            ck = "tree_csr" if kind in ("dt", "rf") else (kind if kind in ("nb", "xgb") else "linear")
            if ck not in mat_cache_tr_va:
                mat_cache_tr_va[ck] = build_feature_matrices(kind, feat_set, tr_df, va_df, hf_cols)
            Xtr, Xva = mat_cache_tr_va[ck]

            # Ensure default_params is in grid
            grid_to_run = list(grid)
            if default_params not in grid_to_run:
                grid_to_run.insert(0, default_params)

            trials_this = []
            default_val_metrics = None

            for idx, params in enumerate(grid_to_run):
                m = make_model(kind, params)
                m.fit(Xtr, y_tr)
                pred, prob = get_prob_and_pred(kind, m, Xva)
                sc = eval_scores(y_va, pred, prob)
                is_def = (params == default_params)
                if is_def:
                    default_val_metrics = sc
                rec = dict(
                    feat_set=feat_set,
                    model=model_name,
                    trial_id=idx,
                    is_default=is_def,
                    params_json=json.dumps(params, sort_keys=True),
                    **sc,
                )
                trials_this.append((sc, params, rec))
                all_trials.append(rec)

            # Pick best on `val`: sort by (val_f1, val_auc, val_accuracy, is_default) descending
            trials_this.sort(
                key=lambda x: (
                    round(x[0]["f1"], 6),
                    round(x[0]["auc"], 6),
                    round(x[0]["accuracy"], 6),
                    1 if x[2]["is_default"] else 0,
                ),
                reverse=True,
            )
            best_sc, best_params, best_rec = trials_this[0]

            delta_val_f1 = best_sc["f1"] - default_val_metrics["f1"]
            print(
                f"  {model_name:20s} | trials={len(grid_to_run):2d} | "
                f"val F1: {default_val_metrics['f1']*100:5.2f}% -> {best_sc['f1']*100:5.2f}% "
                f"({delta_val_f1*100:+5.2f}%) | AUC={best_sc['auc']:.4f} | best={best_params}",
                flush=True,
            )

            best_summary.append(dict(
                feat_set=feat_set,
                model=model_name,
                n_trials=len(grid_to_run),
                default_val_acc=round(default_val_metrics["accuracy"], 4),
                default_val_f1=round(default_val_metrics["f1"], 4),
                default_val_auc=round(default_val_metrics["auc"], 4),
                tuned_val_acc=round(best_sc["accuracy"], 4),
                tuned_val_prec=round(best_sc["precision"], 4),
                tuned_val_rec=round(best_sc["recall"], 4),
                tuned_val_f1=round(best_sc["f1"], 4),
                tuned_val_auc=round(best_sc["auc"], 4),
                val_f1_gain=round(delta_val_f1, 4),
                val_FP=best_sc["FP"],
                val_FN=best_sc["FN"],
                default_params=json.dumps(default_params, sort_keys=True),
                best_params=json.dumps(best_params, sort_keys=True),
            ))
            best_params_json[f"{feat_set}__{model_name}"] = {
                "default": default_params,
                "best": best_params,
                "val_f1_default": round(default_val_metrics["f1"], 4),
                "val_f1_tuned": round(best_sc["f1"], 4),
            }

            # --- SINGLE-SHOT FINAL EVALUATION ON UNTOUCHED `test` (N=268) ---
            if ck not in mat_cache_tr_te:
                mat_cache_tr_te[ck] = build_feature_matrices(kind, feat_set, tr_df, te_df, hf_cols)
            if ck not in mat_cache_trva_te:
                mat_cache_trva_te[ck] = build_feature_matrices(kind, feat_set, trva_df, te_df, hf_cols)

            Xtr_t, Xte_t = mat_cache_tr_te[ck]
            Xtrva_t, Xte_trva = mat_cache_trva_te[ck]

            # (a) Default (train -> test)
            m_def = make_model(kind, default_params).fit(Xtr_t, y_tr)
            p_def, pr_def = get_prob_and_pred(kind, m_def, Xte_t)
            sc_def = eval_scores(y_te, p_def, pr_def)
            test_rows.append(dict(feat_set=feat_set, model=model_name, setting="default_train_to_test", **sc_def))

            # (b) Tuned (train -> test)
            m_tun = make_model(kind, best_params).fit(Xtr_t, y_tr)
            p_tun, pr_tun = get_prob_and_pred(kind, m_tun, Xte_t)
            sc_tun = eval_scores(y_te, p_tun, pr_tun)
            test_rows.append(dict(feat_set=feat_set, model=model_name, setting="tuned_train_to_test", **sc_tun))

            # (c) Tuned Refit (train+val -> test)
            m_ref = make_model(kind, best_params).fit(Xtrva_t, y_trva)
            p_ref, pr_ref = get_prob_and_pred(kind, m_ref, Xte_trva)
            sc_ref = eval_scores(y_te, p_ref, pr_ref)
            test_rows.append(dict(feat_set=feat_set, model=model_name, setting="tuned_refit_trainval_to_test", **sc_ref))

    pd.DataFrame(all_trials).to_csv(out / "val_tuning_all_trials.csv", index=False)
    best_df = pd.DataFrame(best_summary)
    best_df.to_csv(out / "val_best_params.csv", index=False)
    with open(out / "val_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params_json, f, indent=2, ensure_ascii=False)

    test_df = pd.DataFrame(test_rows)
    for col in ("accuracy", "precision", "recall", "f1", "auc", "brier"):
        test_df[col] = test_df[col].round(4)
    test_df.to_csv(out / "test_final_comparison.csv", index=False)

    # --- CALIBRATION & 3-COLOR RISK BANDS ON TOP TUNED MODELS (val -> verified on test) ---
    # Pick overall best on `val` for `tfidf` (Context) and `combined` (Context+Content)
    risk_rows = []
    for target_fs in ("tfidf", "combined"):
        top_row = best_df[best_df.feat_set == target_fs].sort_values(
            ["tuned_val_f1", "tuned_val_auc"], ascending=False
        ).iloc[0]
        m_name = top_row["model"]
        kind = MODEL_SPECS[m_name][0]
        params = json.loads(top_row["best_params"])

        Xtr, Xva = build_feature_matrices(kind, target_fs, tr_df, va_df, hf_cols)
        _, Xte = build_feature_matrices(kind, target_fs, tr_df, te_df, hf_cols)

        base_m = make_model(kind, params)
        # Calibrate using 3-fold CV inside `train` so `val` stays pure for threshold checking
        cal_m = CalibratedClassifierCV(base_m, method="sigmoid", cv=3)
        cal_m.fit(Xtr, y_tr)
        p_va = cal_m.predict_proba(Xva)[:, 1]
        p_te = cal_m.predict_proba(Xte)[:, 1]

        # Also fit calibrated model on train+val -> test for final production check
        Xtrva, Xte_tv = build_feature_matrices(kind, target_fs, trva_df, te_df, hf_cols)
        cal_tv = CalibratedClassifierCV(make_model(kind, params), method="sigmoid", cv=5)
        cal_tv.fit(Xtrva, y_trva)
        p_te_tv = cal_tv.predict_proba(Xte_tv)[:, 1]

        for split_tag, yy, probs in [
            ("val (train->val)", y_va, p_va),
            ("test (train->test)", y_te, p_te),
            ("test (train+val->test)", y_te, p_te_tv),
        ]:
            brier = round(brier_score_loss(yy, probs), 4)
            auc = round(roc_auc_score(yy, probs), 4)
            for lo, hi in [(0.2, 0.8), (0.3, 0.7), (0.4, 0.8)]:
                zone = np.where(probs < lo, "green", np.where(probs < hi, "yellow", "red"))
                rec = dict(
                    feat_set=target_fs,
                    model=m_name,
                    eval_split=split_tag,
                    auc=auc,
                    brier=brier,
                    green_below=lo,
                    red_from=hi,
                )
                for z in ("green", "yellow", "red"):
                    mk = (zone == z)
                    rec[f"{z}_n"] = int(mk.sum())
                    rec[f"{z}_scam_pct"] = round(100.0 * yy[mk].mean(), 1) if mk.sum() else None
                risk_rows.append(rec)

    risk_df = pd.DataFrame(risk_rows)
    risk_df.to_csv(out / "val_vs_test_risk_bands.csv", index=False)

    print("\n" + "=" * 88)
    print("FINAL COMPARISON ON UNTOUCHED TEST SET (N=268: 134 Normal / 134 Scam)")
    print("=" * 88)
    piv = test_df.pivot_table(index=["feat_set", "model"], columns="setting", values="f1")
    cols_ord = ["default_train_to_test", "tuned_train_to_test", "tuned_refit_trainval_to_test"]
    piv = piv[cols_ord]
    piv["gain_tuned"] = (piv["tuned_train_to_test"] - piv["default_train_to_test"]).round(4)
    piv["gain_refit"] = (piv["tuned_refit_trainval_to_test"] - piv["default_train_to_test"]).round(4)
    print(piv.to_string())

    print("\n--- 3-COLOR RISK BANDS (0.20 / 0.80) ---")
    print(risk_df[(risk_df.green_below == 0.2) & (risk_df.red_from == 0.8)].to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s -> saved to {out}")
    if args.report:
        import subprocess
        ver_name = out.resolve().parent.name
        subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).parent / "make_report.py"),
                        "--run", ver_name, "--base", args.base, "--tuned-dir", out.name, "--data", args.data], check=True)


if __name__ == "__main__":
    main()
