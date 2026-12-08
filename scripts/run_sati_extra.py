#!/usr/bin/env python3
"""SATI - การวิเคราะห์เพิ่มเติมตามคอมเมนต์การสอบ proposal
 1) Context (TF-IDF) vs Content (handcrafted 25) vs Context+Content (ต่อเวกเตอร์) - อ.จิ๊ก
 2) เลือกโมเดลให้เหมาะกับงาน: เทียบ 6 โมเดล (รวม Decision Tree) + repeated CV หลาย seed - อ.น้ำฝน
 3) Probability -> % ความเสี่ยง -> 3 ระดับ เขียว/เหลือง/แดง (threshold) - อ.แป๊ก/อ.น้ำฝน
 4) จำนวนฟีเจอร์ และ top features ที่อธิบายได้
"""
import argparse, json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, brier_score_loss)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from pythainlp.tokenize import word_tokenize
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
from run_sati_cv import prep

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset/ver3/v3_ml.csv")
ap.add_argument("--out", default="results/ver3/cv_3seeds_extra")
ap.add_argument("--report", action="store_true", help="สร้างรายงานมาตรฐาน (report.html/pdf + charts) ต่อท้ายทันที")
ap.add_argument("--base", default="auto", help="baseline สำหรับ --report (เช่น ver3 | auto | none)")
args = ap.parse_args()

OUT = Path(args.out); OUT.mkdir(exist_ok=True, parents=True)
df = pd.read_csv(args.data)
df["text_prep"] = df["text_masked"].map(prep)
df["toks"] = df["text_prep"].map(lambda t: [w for w in word_tokenize(t, engine="newmm", keep_whitespace=False) if w.strip()])
hf_cols = [c for c in df.columns if c.startswith("hf_")]
y = df["label"].values
real = (df["source_type"] != "augmented_no_source").values
ident = lambda x: x


def tfidf(kind):
    return TfidfVectorizer(tokenizer=ident, preprocessor=ident, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), min_df=2, max_features=3000 if kind in ("dt", "rf", "xgb") else 20000,
                           sublinear_tf=True)


def feats(kind, fs, tr, te):
    a, b = [], []
    if fs in ("context", "both"):
        v = tfidf(kind).fit(tr["toks"]); a.append(v.transform(tr["toks"])); b.append(v.transform(te["toks"]))
    if fs in ("content", "both"):
        h1, h2 = np.log1p(tr[hf_cols].values.astype(float)), np.log1p(te[hf_cols].values.astype(float))
        s = MinMaxScaler() if kind == "nb" else StandardScaler()
        h1, h2 = s.fit_transform(h1), s.transform(h2)
        if kind == "nb": h1, h2 = np.clip(h1, 0, None), np.clip(h2, 0, None)
        a.append(csr_matrix(h1)); b.append(csr_matrix(h2))
    A, B = hstack(a).tocsr(), hstack(b).tocsr()
    if kind == "xgb": A, B = A.toarray(), B.toarray()
    return A, B


MODELS = {
    "Logistic Regression": ("lr", LogisticRegression(max_iter=3000, C=2, class_weight="balanced")),
    "Multinomial NB": ("nb", MultinomialNB(alpha=0.3)),
    "Linear SVM": ("svm", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)),
    "Decision Tree": ("dt", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
    "Random Forest": ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)),
    "XGBoost": ("xgb", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric="logloss", n_jobs=-1, random_state=42)),
}
SEEDS = [42, 7, 2024]
rows, proba_store = [], {}
for seed in SEEDS:
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, groups=df.group_id))
    for fs in ("context", "content", "both"):
        for name, (kind, m) in MODELS.items():
            if fs == "content" and kind == "nb" and False: pass
            oof = np.zeros(len(df))
            for i, (tr, te) in enumerate(folds, 1):
                A, B = feats(kind, fs, df.iloc[tr], df.iloc[te])
                p = clone(m).fit(A, y[tr]).predict_proba(B)[:, 1]
                oof[te] = p
                mk = real[te]; pr = (p >= .5).astype(int)
                rows.append(dict(seed=seed, fold=i, feat=fs, model=name, accuracy=accuracy_score(y[te][mk], pr[mk]),
                                 precision=precision_score(y[te][mk], pr[mk]), recall=recall_score(y[te][mk], pr[mk]),
                                 f1=f1_score(y[te][mk], pr[mk]), auc=roc_auc_score(y[te][mk], p[mk]),
                                 brier=brier_score_loss(y[te][mk], p[mk])))
            proba_store[(seed, fs, name)] = oof
            print("done", seed, fs, name, flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "cv_all_folds.csv", index=False)
g = res.groupby(["feat", "model"])[["accuracy", "precision", "recall", "f1", "auc", "brier"]].agg(["mean", "std"]).round(4)
g.columns = [f"{a}_{b}" for a, b in g.columns]; g = g.reset_index(); g.to_csv(OUT / "summary_real_only.csv", index=False)
print(g[["feat", "model", "accuracy_mean", "f1_mean", "f1_std", "auc_mean"]].to_string())

# ---- ความเสี่ยง 3 ระดับ จากโมเดลที่ดีที่สุด (both) ----
best = g[g.feat == "both"].sort_values("f1_mean", ascending=False).iloc[0].model
print("best both:", best)
oof = np.mean([proba_store[(s, "both", best)] for s in SEEDS], axis=0)
lv = []
for lo, hi in [(0.3, 0.7), (0.2, 0.8), (0.4, 0.6), (0.2, 0.9), (0.1, 0.5), (0.3, 0.9)]:
    zone = np.where(oof < lo, "green", np.where(oof < hi, "yellow", "red"))[real]
    yy = y[real]
    r = dict(green_below=lo, red_from=hi)
    for z in ("green", "yellow", "red"):
        mk = zone == z
        r[f"{z}_n"] = int(mk.sum()); r[f"{z}_scam_pct"] = round(100 * yy[mk].mean(), 1) if mk.sum() else None
    lv.append(r)
lv = pd.DataFrame(lv); lv.to_csv(OUT / "risk_levels.csv", index=False); print(lv.to_string())
# calibration bins
bins = pd.cut(oof[real], [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0], include_lowest=True)
cal = pd.DataFrame({"bin": bins, "y": y[real]}).groupby("bin").y.agg(["count", "mean"]).round(3)
cal.to_csv(OUT / "calibration_bins.csv"); print(cal)

# ---- error analysis ----
d = df.assign(prob=oof)[real]
fn = d[(d.label == 1) & (d.prob < .5)].sort_values("prob").head(15)
fp = d[(d.label == 0) & (d.prob >= .5)].sort_values("prob", ascending=False).head(15)
fn[["id", "source_type", "label_status", "prob", "text_masked"]].to_csv(OUT / "top_false_negative.csv", index=False)
fp[["id", "source_type", "label_status", "prob", "text_masked"]].to_csv(OUT / "top_false_positive.csv", index=False)
src = d.assign(pred=(d.prob >= .5).astype(int)).groupby("source_type").apply(
    lambda x: pd.Series(dict(n=len(x), acc=accuracy_score(x.label, x.pred)))).round(4)
src.to_csv(OUT / "per_source.csv"); print(src)
print("label_status:", df.label_status.value_counts().to_dict())

# ---- top features (LR บนชุด both ฝึกทั้งชุด) ----
v = tfidf("lr").fit(df.toks); X1 = v.transform(df.toks)
s = StandardScaler(); H = s.fit_transform(np.log1p(df[hf_cols].values.astype(float)))
lr = LogisticRegression(max_iter=3000, C=2, class_weight="balanced").fit(hstack([X1, csr_matrix(H)]).tocsr(), y)
names = list(v.get_feature_names_out()) + hf_cols
co = pd.Series(lr.coef_[0], index=names).sort_values()
pd.concat([co.head(15), co.tail(15)]).to_csv(OUT / "top_features_lr.csv")
json.dump(dict(n_tfidf=len(v.get_feature_names_out()), n_hf=len(hf_cols), n_rows=len(df), n_real=int(real.sum()),
               n_groups=int(df.group_id.nunique()), scam_pct=round(100 * y.mean(), 1)), open(OUT / "meta.json", "w"))
print(co.head(10)); print(co.tail(10))
if args.report:
    import subprocess
    ver_name = OUT.resolve().parent.name
    subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).parent / "make_report.py"),
                    "--run", ver_name, "--base", args.base, "--extra-dir", OUT.name, "--data", args.data], check=True)
