#!/usr/bin/env python3
"""เปรียบเทียบ Context / Content / ต่อเวกเตอร์ (5 โมเดล × 3 seeds × 5 folds)
บน Dataset เก่า v1 (5,192 แถว จาก docs/data/sati_docs.db)
เทียบกับ Dataset ปัจจุบัน v2.0 (cv_results_extra/summary_real_only.csv)

เงื่อนไขของชุดเก่า v1:
- ข้อมูลทั้งหมด 5,192 แถว (augmented 72% + real 28%, ยังมี <#>/autofill)
- แบ่ง 5-Fold ด้วย template_id (แบบเดิมของ v1 ที่ยังมี leakage 19.1%) และวัดผลรวมทุกแถว (all)
  + เก็บผลวัดแบบสุ่ม (StratifiedKFold) และแบบ real_only ไว้เทียบด้วย
"""
import sqlite3, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from pythainlp.tokenize import word_tokenize
warnings.filterwarnings("ignore")

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ROOT / "dataset" / "scripts"))
from run_sati_cv import prep
from clean_and_verify_dataset import extract_handcrafted_25

OUT = ROOT / "results" / "ver1"
OUT.mkdir(exist_ok=True)

con = sqlite3.connect(ROOT / "docs/data/sati_docs.db")
df = pd.read_sql_query("SELECT * FROM dataset_messages", con)
con.close()

# สกัด 25 handcrafted features จาก text ของ v1 (แบบที่ยังไม่ตัด <#>/autofill)
hf_df = pd.DataFrame([extract_handcrafted_25(str(t)) for t in df["text"]])
hf_cols = list(hf_df.columns)
df = pd.concat([df, hf_df], axis=1)

df["text_prep"] = df["text_masked"].map(prep)
df["toks"] = df["text_prep"].map(
    lambda t: [w for w in word_tokenize(t, engine="newmm", keep_whitespace=False) if w.strip()]
)
y = df["label"].values
real = (df["source_type"] != "augmented_no_source").values
ident = lambda x: x


def tfidf(kind):
    return TfidfVectorizer(
        tokenizer=ident, preprocessor=ident, token_pattern=None, lowercase=False,
        ngram_range=(1, 2), min_df=2,
        max_features=3000 if kind in ("rf", "xgb") else 20000,
        sublinear_tf=True,
    )


def feats(kind, fs, tr, te):
    a, b = [], []
    if fs in ("context", "both"):
        v = tfidf(kind).fit(tr["toks"])
        a.append(v.transform(tr["toks"]))
        b.append(v.transform(te["toks"]))
    if fs in ("content", "both"):
        h1 = np.log1p(tr[hf_cols].values.astype(float))
        h2 = np.log1p(te[hf_cols].values.astype(float))
        s = MinMaxScaler() if kind == "nb" else StandardScaler()
        h1, h2 = s.fit_transform(h1), s.transform(h2)
        if kind == "nb":
            h1, h2 = np.clip(h1, 0, None), np.clip(h2, 0, None)
        a.append(csr_matrix(h1))
        b.append(csr_matrix(h2))
    A, B = hstack(a).tocsr(), hstack(b).tocsr()
    if kind == "xgb":
        A, B = A.astype(np.float32), B.astype(np.float32)
    return A, B


MODELS = {
    "Logistic Regression": ("lr", LogisticRegression(max_iter=3000, C=2, class_weight="balanced")),
    "Multinomial NB": ("nb", MultinomialNB(alpha=0.3)),
    "Linear SVM": ("svm", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)),
    "Random Forest": ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)),
    "XGBoost": ("xgb", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric="logloss", n_jobs=-1, random_state=42)),
}

SEEDS = [42, 7, 2024]
rows = []

for split_mode in ("v1_template_group", "v1_random_stratified"):
    for seed in SEEDS:
        if split_mode == "v1_template_group":
            folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, groups=df.template_id))
        else:
            folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(df, y))
        for fs in ("context", "content", "both"):
            for name, (kind, m) in MODELS.items():
                for i, (tr, te) in enumerate(folds, 1):
                    A, B = feats(kind, fs, df.iloc[tr], df.iloc[te])
                    p = clone(m).fit(A, y[tr]).predict_proba(B)[:, 1]
                    pr = (p >= 0.5).astype(int)
                    for scope, mk in (("all", np.ones(len(te), bool)), ("real_only", real[te])):
                        rows.append(dict(
                            split_mode=split_mode, scope=scope, seed=seed, fold=i, feat=fs, model=name,
                            accuracy=accuracy_score(y[te][mk], pr[mk]),
                            precision=precision_score(y[te][mk], pr[mk], zero_division=0),
                            recall=recall_score(y[te][mk], pr[mk], zero_division=0),
                            f1=f1_score(y[te][mk], pr[mk], zero_division=0),
                            auc=roc_auc_score(y[te][mk], p[mk]),
                        ))
                print(f"done {split_mode} s={seed} {fs:7s} {name}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT / "v1_all_folds.csv", index=False)
g = (res.groupby(["split_mode", "scope", "feat", "model"])[["accuracy", "precision", "recall", "f1", "auc"]]
     .agg(["mean", "std"]).round(4))
g.columns = [f"{a}_{b}" for a, b in g.columns]
g = g.reset_index()
g.to_csv(OUT / "v1_summary.csv", index=False)

for sm in ("v1_template_group", "v1_random_stratified"):
    for sc in ("all", "real_only"):
        print(f"\n=== {sm} | {sc} ===")
        sub = g[(g.split_mode == sm) & (g.scope == sc)]
        print(sub.pivot(index="model", columns="feat", values="f1_mean").round(4).to_string())
