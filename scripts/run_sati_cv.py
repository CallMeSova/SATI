#!/usr/bin/env python3
"""
SATI - Stratified Group 5-Fold Cross-Validation บน sati_dataset_ml_ready_v2.csv

ทำตามที่ proposal ระบุ (หัวข้อ 1.4.2.5):
  - Stratified Group 5-Fold โดยจัดกลุ่มด้วย group_id (ข้อความที่ซ้ำ/คล้ายกันอยู่ fold เดียวกัน)
  - TF-IDF unigram + bigram (ตัดคำด้วย PyThaiNLP) ผสมกับ handcrafted features 25 ตัว
  - เทียบ 6 โมเดล: Logistic Regression, Multinomial NB, Linear SVM, Decision Tree, Random Forest, XGBoost
  - TF-IDF ถูก fit ใหม่ในแต่ละ fold จากข้อมูลฝึกของ fold นั้นเท่านั้น (ไม่รั่ว)
  - Scam = positive class

วิธีรัน:
    pip install pandas scikit-learn pythainlp xgboost
    python run_sati_cv.py --data dataset\sati_dataset_ml_ready_v2.csv --out cv_results

ถ้าไม่มี pythainlp จะใช้ char n-gram TF-IDF แทน (fallback)
ถ้าไม่มี xgboost จะใช้ HistGradientBoosting แทน
"""
import argparse
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

try:
    from pythainlp.tokenize import word_tokenize
    HAVE_PYTHAINLP = True
except Exception:
    HAVE_PYTHAINLP = False

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

PLACEHOLDERS = {
    "<URL>": " tokurl ", "<PHONE>": " tokphone ", "<OTP>": " tokotp ",
    "<ACCOUNT>": " tokaccount ", "<EMAIL>": " tokemail ", "<NUMBER>": " toknum ",
    "<LINE_ID>": " toklineid ", "<NAME>": " tokname ", "<n>": " tokname ",
}


def prep(text: str) -> str:
    for k, v in PLACEHOLDERS.items():
        text = text.replace(k, v)
    return re.sub(r"\s+", " ", text).strip()


def thai_tokenizer(text: str):
    return [t for t in word_tokenize(text, engine="newmm", keep_whitespace=False) if t.strip()]


def make_tfidf(max_features=20000):
    if HAVE_PYTHAINLP:
        return TfidfVectorizer(tokenizer=thai_tokenizer, token_pattern=None, lowercase=True,
                               ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                           max_features=max_features, sublinear_tf=True)


def get_models():
    models = {
        "Logistic Regression": ("lr", LogisticRegression(max_iter=3000, C=2, class_weight="balanced")),
        "Multinomial NB": ("nb", MultinomialNB(alpha=0.3)),
        "Linear SVM": ("svm", LinearSVC(C=0.5, class_weight="balanced")),
        "Decision Tree": ("dt", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
        "Random Forest": ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                       n_jobs=-1, random_state=42)),
    }
    if HAVE_XGB:
        models["XGBoost"] = ("xgb", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                                  eval_metric="logloss", n_jobs=-1, random_state=42))
    else:
        models["HistGradientBoosting (แทน XGBoost)"] = ("hgb", HistGradientBoostingClassifier(
            max_iter=60, learning_rate=0.1, random_state=42))
    return models


def build_features(kind, feat_set, tr, te, hf_cols):
    """คืน (Xtr, Xte) โดย fit ทุกอย่างจากข้อมูลฝึกของ fold นั้นเท่านั้น"""
    parts_tr, parts_te = [], []
    if feat_set in ("tfidf", "combined"):
        tf = make_tfidf(3000 if kind in ("dt", "rf", "hgb", "xgb") else 20000).fit(tr["text_prep"])
        parts_tr.append(tf.transform(tr["text_prep"]))
        parts_te.append(tf.transform(te["text_prep"]))
    if feat_set in ("hf", "combined"):
        htr, hte = np.log1p(tr[hf_cols].values.astype(float)), np.log1p(te[hf_cols].values.astype(float))
        sc = MinMaxScaler() if kind == "nb" else StandardScaler()
        htr, hte = sc.fit_transform(htr), sc.transform(hte)
        if kind == "nb":
            htr, hte = np.clip(htr, 0, None), np.clip(hte, 0, None)
        parts_tr.append(csr_matrix(htr))
        parts_te.append(csr_matrix(hte))
    Xtr, Xte = hstack(parts_tr).tocsr(), hstack(parts_te).tocsr()
    if kind in ("hgb", "xgb") or (kind == "rf" and False):
        Xtr, Xte = Xtr.toarray(), Xte.toarray()
    return Xtr, Xte


def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/ver3/v3_ml.csv")
    ap.add_argument("--out", default="results/ver3/cv_5fold")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--feat_sets", default="tfidf,hf,combined",
                    help="รันทีละชุดได้ เช่น --feat_sets combined (ผลจะถูกบันทึกแยกไฟล์ แล้วใช้ --aggregate รวม)")
    ap.add_argument("--aggregate", action="store_true", help="รวมผลจากไฟล์ที่บันทึกไว้เป็นตารางสรุป")
    ap.add_argument("--report", action="store_true", help="สร้างรายงานมาตรฐาน (report.html/pdf + charts) ต่อท้ายทันที")
    ap.add_argument("--base", default="auto", help="baseline สำหรับ --report (เช่น ver3 | auto | none)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(args.data)
    y = df["label"].values
    real_mask = (df["source_type"] != "augmented_no_source").values

    if args.aggregate:
        res = pd.concat([pd.read_csv(f) for f in sorted(out.glob("cv_fold_results_*.csv"))])
        summ = (res.groupby(["scope", "feat_set", "model"])[["accuracy", "precision", "recall", "f1"]]
                .agg(["mean", "std"]).round(4))
        summ.columns = [f"{a}_{b}" for a, b in summ.columns]
        summ.reset_index().to_csv(out / "cv_summary.csv", index=False)
        ho = pd.concat([pd.read_csv(f) for f in sorted(out.glob("holdout_test_*.csv"))
                        if f.name != "holdout_test_results.csv"])
        ho.to_csv(out / "holdout_test_results.csv", index=False)
        best = (summ.reset_index().query("scope == 'real_only' and feat_set == 'combined'")
                .sort_values("f1_mean", ascending=False).iloc[0])
        oof = np.load(out / f"oof_combined_{re.sub(r'[^A-Za-z0-9]+', '_', best.model)}.npy")
        cm = confusion_matrix(y[real_mask], oof[real_mask])
        pd.DataFrame(cm, index=["true_normal", "true_scam"], columns=["pred_normal", "pred_scam"]).to_csv(
            out / "confusion_matrix_best_real_only.csv")
        tmp = df.assign(pred=oof)
        by_src = tmp.groupby("source_type").apply(
            lambda g: pd.Series(dict(n=len(g), accuracy=accuracy_score(g.label, g.pred),
                                     recall_scam=recall_score(g.label, g.pred, zero_division=0)))).round(4)
        by_src.to_csv(out / "per_source_best.csv")
        print("best combined (real_only):", best.model); print(cm); print(by_src)
        if args.report:
            ver_name = out.resolve().parent.name
            subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).parent / "make_report.py"),
                            "--run", ver_name, "--base", args.base, "--cv-dir", out.name, "--data", args.data], check=True)
        return

    df["text_prep"] = df["text_masked"].map(prep)
    hf_cols = [c for c in df.columns if c.startswith("hf_")]
    print(f"tokenizer: {'PyThaiNLP newmm word 1-2gram' if HAVE_PYTHAINLP else 'char_wb 2-4gram (fallback)'}")
    print(f"gradient boosting: {'XGBoost' if HAVE_XGB else 'HistGradientBoosting (fallback)'}")

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    folds = list(skf.split(df, y, groups=df["group_id"]))
    rows = []
    for i, (tr, te) in enumerate(folds, 1):
        assert not set(df.group_id.iloc[tr]) & set(df.group_id.iloc[te]), "group รั่วข้าม fold"
        t = df.iloc[te]
        rows.append(dict(fold=i, train_n=len(tr), test_n=len(te), test_scam_pct=round(100 * t.label.mean(), 1),
                         test_real_n=int((t.source_type != "augmented_no_source").sum()),
                         test_groups=t.group_id.nunique()))
    fold_info = pd.DataFrame(rows)
    fold_info.to_csv(out / "fold_composition.csv", index=False)
    print(fold_info.to_string(index=False))

    from sklearn.base import clone
    tr_i = np.where(df.split == "train")[0]
    te_i = np.where(df.split == "test")[0]
    for feat_set in args.feat_sets.split(","):
        results, ho = [], []
        for name, (kind, model) in get_models().items():
            oof = np.zeros(len(df), dtype=int)
            for i, (tr, te) in enumerate(folds, 1):
                Xtr, Xte = build_features(kind, feat_set, df.iloc[tr], df.iloc[te], hf_cols)
                p = clone(model).fit(Xtr, y[tr]).predict(Xte)
                oof[te] = p
                for scope, mask in [("all", np.ones(len(te), bool)), ("real_only", real_mask[te])]:
                    r = metrics(y[te][mask], p[mask])
                    r.update(feat_set=feat_set, model=name, fold=i, scope=scope, n=int(mask.sum()))
                    results.append(r)
            np.save(out / f"oof_{feat_set}_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.npy", oof)
            # hold-out ตาม split ที่ให้มา (train -> test จริง)
            Xtr, Xte = build_features(kind, feat_set, df.iloc[tr_i], df.iloc[te_i], hf_cols)
            p = clone(model).fit(Xtr, y[tr_i]).predict(Xte)
            r = metrics(y[te_i], p)
            tn, fp, fn, tp = confusion_matrix(y[te_i], p).ravel()
            r.update(feat_set=feat_set, model=name, TN=tn, FP=fp, FN=fn, TP=tp)
            ho.append(r)
            print(f"done {feat_set:9s} {name}", flush=True)
        pd.DataFrame(results).to_csv(out / f"cv_fold_results_{feat_set}.csv", index=False)
        pd.DataFrame(ho).round(4).to_csv(out / f"holdout_test_{feat_set}.csv", index=False)


if __name__ == "__main__":
    main()
