# เจาะลึก 5-Fold Cross-Validation ใน SATI: ตั้งแต่รับ CSV จนจบครบ 5 รอบ (อธิบายโค้ดทีละบรรทัด)

เอกสารนี้อธิบายกระบวนการทำ **Stratified Group 5-Fold Cross-Validation** ใน [run_sati_cv.py](file:///d:/SATI/run_sati_cv.py) แบบละเอียดทีละขั้น ตั้งแต่เปิดไฟล์ [sati_dataset_ml_ready_v2.csv](file:///d:/SATI/dataset/sati_dataset_ml_ready_v2.csv) จนได้ผลสรุปและไฟล์เอาต์พุตทั้งหมด พร้อมตัวอย่างข้อมูลจริง (`SMS_00989`), ขนาดเมทริกซ์จริง (`shape`), และเหตุผลว่าทำไมโค้ดถึงเขียนแบบนั้น

---

## 0. ภาพรวมลำดับการทำงานทั้งหมด (End-to-End Flow)

```mermaid
flowchart TD
    A["1. อ่าน CSV<br/>sati_dataset_ml_ready_v2.csv<br/>2,219 แถว × 33 คอลัมน์"] --> B["2. เตรียมคอลัมน์ก่อนแบ่ง<br/>y = label, real_mask, hf_cols 25 ตัว<br/>prep(): แปลง &lt;URL&gt; → tokurl ฯลฯ"]
    B --> C["3. แบ่ง 5-Fold กันรั่ว<br/>StratifiedGroupKFold(n_splits=5, seed=42)<br/>จัดกลุ่มด้วย group_id 1,407 กลุ่ม + assert 0 รั่ว"]
    C --> D["4. ลูปนอก: 3 ชุดฟีเจอร์ × 5 โมเดล<br/>(tfidf / hf / combined) × (LR, NB, SVM, RF, XGB)<br/>จองอาเรย์ oof = zeros(2,219)"]
    D --> E["5. ลูปใน: วนทีละ Fold (i = 1 ถึง 5)<br/>tr = 4 ส่วน (~1,775 แถว) | te = 1 ส่วน (~444 แถว)"]
    E --> F["6. build_features(): สกัดฟีเจอร์ใหม่ทุกรอบ<br/>TF-IDF .fit(tr) เท่านั้น + Scaler .fit(tr) เท่านั้น<br/>hstack() ต่อเวกเตอร์ → Xtr, Xte"]
    F --> G["7. ฝึกและทาย<br/>p = clone(model).fit(Xtr, y[tr]).predict(Xte)<br/>เติม oof[te] = p"]
    G --> H["8. วัดผลรอบที่ i<br/>all (~444 แถว) และ real_only (~290 แถวจริง)<br/>เก็บ Acc / Prec / Rec / F1"]
    H -->|"ยังไม่ครบ 5 รอบ"| E
    H -->|"ครบ 5 รอบ"| I["9. บันทึก oof_*.npy + ทดสอบ Hold-out<br/>ฝึกบน split=='train' (1,711) → ทาย split=='test' (291)"]
    I --> J["10. รันโหมด --aggregate<br/>เฉลี่ย ± SD → cv_summary.csv<br/>Confusion Matrix + แยกรายแหล่งจาก oof"]
```

---

## ขั้นที่ 1: โหลดไฟล์ CSV และแยกองค์ประกอบพื้นฐาน

อ้างอิงโค้ด: [run_sati_cv.py L131–L133](file:///d:/SATI/run_sati_cv.py#L131-L133) และ [L157–L158](file:///d:/SATI/run_sati_cv.py#L157-L158)

```python
df = pd.read_csv(args.data)
y = df["label"].values
real_mask = (df["source_type"] != "augmented_no_source").values
...
df["text_prep"] = df["text_masked"].map(prep)
hf_cols = [c for c in df.columns if c.startswith("hf_")]
```

### อธิบายทีละบรรทัด
1. **`df = pd.read_csv(args.data)`**
   - อ่านไฟล์ `dataset/sati_dataset_ml_ready_v2.csv` ได้ DataFrame ขนาด **`(2219, 33)`**
   - คอลัมน์ทั้งหมด 33 ตัวแบ่งเป็น:
     - `text_masked` (1 คอลัมน์) → ใช้ทำ TF-IDF (ฝั่ง Context)
     - `hf_01_char_len` ถึง `hf_25_kw_vas_cred` (25 คอลัมน์) → ฟีเจอร์เชิงตัวเลขที่สกัดไว้ก่อน mask แล้ว (ฝั่ง Content)
     - `label` (1 คอลัมน์) → เฉลย `0 = normal` (`986` แถว), `1 = scam` (`1,233` แถว)
     - คอลัมน์กำกับที่ **ไม่นำเข้าโมเดล** (6 คอลัมน์): `id`, `group_id`, `split`, `source_type`, `label_status`, `dataset_version`
2. **`y = df["label"].values`**
   - ดึงคำตอบออกมาเป็น NumPy array 1 มิติ ยาว `2,219` ค่า (`0` กับ `1`)
3. **`real_mask = (df["source_type"] != "augmented_no_source").values`**
   - สร้างอาเรย์ `True/False` ยาว `2,219` ช่อง
   - **`True` = ข้อมูลจริงที่มีแหล่งที่มา (`1,453` แถว)** ได้แก่ `public_github`, `research_curated`, `real_ocr`
   - **`False` = ข้อมูลสังเคราะห์ (`766` แถว)** ได้แก่ `augmented_no_source`
   - *มีไว้ทำไม?* ตอนฝึก (train) เราใช้ข้อมูลทั้งหมดรวมสังเคราะห์ได้ แต่ตอน **คิดคะแนนหลัก (`real_only`)** เราใช้ `real_mask` กรองเอาเฉพาะ SMS จริงใน test fold มาคิดคะแนน เพื่อไม่ให้ข้อมูลสังเคราะห์ที่ง่ายกว่ามาดึงคะแนนให้เฟ้อ
4. **`hf_cols = [c for c in df.columns if c.startswith("hf_")]`**
   - เลือกชื่อคอลัมน์เฉพาะที่ขึ้นต้นด้วย `"hf_"` → ได้ลิสต์ครบ **25 ชื่อ** เป็นการล็อกไว้ในโค้ดเลยว่าคอลัมน์เมทาดาต้าอย่าง `group_id`, `split`, `source_type`, `id` จะไม่มีทางหลุดเข้าไปเป็นฟีเจอร์ X
5. **`df["text_prep"] = df["text_masked"].map(prep)`**
   - เรียกฟังก์ชัน `prep()` ([L51–L61](file:///d:/SATI/run_sati_cv.py#L51-L61)) แปลงแท็ก placeholder ทุกตัวให้เป็นคำตัวอักษรล้วน:
   ```python
   PLACEHOLDERS = {
       "<URL>": " tokurl ", "<PHONE>": " tokphone ", "<OTP>": " tokotp ",
       "<ACCOUNT>": " tokaccount ", "<EMAIL>": " tokemail ", "<NUMBER>": " toknum ",
       "<LINE_ID>": " toklineid ", "<NAME>": " tokname ", "<n>": " tokname ",
   }

   def prep(text: str) -> str:
       for k, v in PLACEHOLDERS.items():
           text = text.replace(k, v)
       return re.sub(r"\s+", " ", text).strip()
   ```
   - **ทำไมต้องแปลง `<URL>` เป็น `tokurl`?** ถ้าปล่อยไว้เป็น `<URL>` ตัวตัดคำภาษาไทย (`PyThaiNLP newmm`) จะฉีกออกเป็น 3 ชิ้นคือ `'<'`, `'URL'`, `'>'` แต่พอเปลี่ยนเป็น ` tokurl ` (มีเว้นวรรคหัวท้าย) ตัวตัดคำจะเก็บ `'tokurl'` ไว้เป็น **1 โทเคนสมบูรณ์** และจับคู่คำ (bigram) เช่น `'คลิกเลย tokurl'` ได้แม่นยำ

### ตัวอย่างการแปลงข้อมูลจริง 1 แถว (`SMS_00989`)
| ขั้นตอน | ค่าจริงของ `SMS_00989` (`label = 1`, `real_ocr`, `GRP_a84c8e7977`) |
|---|---|
| `text_masked` (จาก CSV) | `ต้อนรับสมาชิกใหม่! รับโปรฝากคุ้ม <NUMBER>% คลิกเลย <URL>` |
| หลังผ่าน `prep()` (`text_prep`) | `ต้อนรับสมาชิกใหม่! รับโปรฝากคุ้ม toknum % คลิกเลย tokurl` |
| หลังผ่าน `thai_tokenizer()` | `['ต้อนรับ', 'สมาชิก', 'ใหม่', '!', 'รับ', 'โปร', 'ฝาก', 'คุ้ม', 'toknum', '%', 'คลิก', 'เลย', 'tokurl']` |
| ตัวอย่างค่า `hf_*` (จาก CSV) | `hf_01_char_len=70`, `hf_02_thai_ratio=0.5286`, `hf_06_url_count=1`, `hf_19_kw_action=1` |

---

## ขั้นที่ 2: แบ่งข้อมูลเป็น 5 Fold แบบ Stratified Group (และตรวจว่าไม่รั่ว)

อ้างอิงโค้ด: [run_sati_cv.py L162–L173](file:///d:/SATI/run_sati_cv.py#L162-L173)

```python
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
folds = list(skf.split(df, y, groups=df["group_id"]))
rows = []
for i, (tr, te) in enumerate(folds, 1):
    assert not set(df.group_id.iloc[tr]) & set(df.group_id.iloc[te]), "group รั่วข้าม fold"
    t = df.iloc[te]
    rows.append(dict(fold=i, train_n=len(tr), test_n=len(te), test_scam_pct=round(100 * t.label.mean(), 1),
                     test_real_n=int((t.source_type != "augmented_no_source").sum()),
                     test_groups=t.group_id.nunique()))
```

### เกิดอะไรขึ้นในบรรทัดเหล่านี้?
1. **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`**
   - **Stratified:** บังคับให้สัดส่วน `scam` vs `normal` ในทุก fold ใกล้เคียงค่าเฉลี่ยทั้งชุด (~55.5%)
   - **Group (`groups=df["group_id"]`):** แบ่งข้อมูลในระดับ **"กลุ่ม"** (`1,407` กลุ่ม) ไม่ใช่แบ่งระดับแถว แปลว่าทุกข้อความที่มีโครงคล้ายกัน (`group_id` เดียวกัน เช่น SMS เทมเพลตเดียวกันที่เปลี่ยนแค่เลข OTP/ลิงก์) จะถูกจัดลง **fold เดียวกันทั้งหมด** ไม่มีทางแยกไปอยู่ `train` แถวหนึ่งและ `test` แถวหนึ่ง
   - **`folds = list(...)`:** ได้ลิสต์ความยาว **5 ตัว** โดยแต่ละตัวคือคู่ `(tr, te)`:
     - `tr` = อาเรย์เลขดัชนีแถว (row indices) สำหรับ **ฝึกสอน** (~1,775 แถว = 80%)
     - `te` = อาเรย์เลขดัชนีแถวสำหรับ **ทดสอบ** (~444 แถว = 20%)
     - ทุกแถวใน 2,219 แถวจะไปอยู่ใน `te` **เพียง 1 รอบพอดี** และอยู่ใน `tr` อีก **4 รอบ**
2. **`assert not set(df.group_id.iloc[tr]) & set(df.group_id.iloc[te])`**
   - หาจุดตัด (intersection `&`) ระหว่างชุด `group_id` ในฝั่งฝึกกับฝั่งทดสอบ
   - ถ้ามีกลุ่มใดรั่วข้ามแม้แต่ 1 กลุ่ม โปรแกรมจะพังทันทีพร้อมข้อความ `"group รั่วข้าม fold"` — ยืนยันได้ด้วยโค้ดว่า **0 leakage**

### ผลการแบ่ง 5 Fold จริง (จาก [fold_composition.csv](file:///d:/SATI/cv_results_full/fold_composition.csv))

| Fold | `train_n` (4 ส่วน) | `test_n` (1 ส่วน) | กลุ่มใน test (`test_groups`) | สัดส่วน Scam ใน test | แถวจริงใน test (`test_real_n`) | แถวสังเคราะห์ใน test *(ถูกตัดตอนวัด `real_only`)* |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 1,775 (1,125 กลุ่ม) | 444 | 282 | 55.6% | 292 | 152 |
| **2** | 1,775 | 444 | 282 | 55.6% | 292 | 152 |
| **3** | 1,775 | 444 | 281 | 55.4% | 293 | 151 |
| **4** | 1,775 | 444 | 281 | 55.6% | 291 | 153 |
| **5** | 1,776 | 443 | 281 | 55.5% | 285 | 158 |
| **รวม** | — | **2,219** | **1,407** | **55.6%** | **1,453** | **766** |

> สังเกตว่า `444+444+444+444+443 = 2,219` แถวพอดี, `282+282+281+281+281 = 1,407` กลุ่มพอดี, และ `292+292+293+291+285 = 1,453` แถวจริงพอดี ไม่มีแถวใดหายหรือซ้ำ

---

## ขั้นที่ 3: เตรียมโมเดลทั้ง 5 ตัว (`get_models`)

อ้างอิงโค้ด: [run_sati_cv.py L76–L90](file:///d:/SATI/run_sati_cv.py#L76-L90)

```python
def get_models():
    models = {
        "Logistic Regression": ("lr", LogisticRegression(max_iter=3000, C=2, class_weight="balanced")),
        "Multinomial NB":      ("nb", MultinomialNB(alpha=0.3)),
        "Linear SVM":          ("svm", LinearSVC(C=0.5, class_weight="balanced")),
        "Random Forest":       ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                             n_jobs=-1, random_state=42)),
    }
    if HAVE_XGB:
        models["XGBoost"] = ("xgb", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                                  eval_metric="logloss", n_jobs=-1, random_state=42))
    else:
        models["HistGradientBoosting (แทน XGBoost)"] = ("hgb", HistGradientBoostingClassifier(...))
    return models
```

* คืน dict ที่มีคู่ `(ชื่อแสดงผล) -> (รหัสสั้น kind, ออบเจกต์โมเดลต้นแบบ)`
* รหัสสั้น `kind` (`"lr"`, `"nb"`, `"svm"`, `"rf"`, `"xgb"`) จะถูกส่งเข้าไปใน `build_features()` เพื่อปรับวิธีสร้างฟีเจอร์ให้เหมาะกับข้อจำกัดของแต่ละโมเดล (เช่น `nb` ห้ามติดลบ, `rf`/`xgb` จำกัด TF-IDF 3,000 คำ)

---

## ขั้นที่ 4: หัวใจสำคัญ — การสกัดและรวมฟีเจอร์ใหม่ทุกรอบ (`build_features`)

อ้างอิงโค้ด: [run_sati_cv.py L64–L73](file:///d:/SATI/run_sati_cv.py#L64-L73) และ [L93–L111](file:///d:/SATI/run_sati_cv.py#L93-L111)

```python
def thai_tokenizer(text: str):
    return [t for t in word_tokenize(text, engine="newmm", keep_whitespace=False) if t.strip()]

def make_tfidf(max_features=20000):
    if HAVE_PYTHAINLP:
        return TfidfVectorizer(tokenizer=thai_tokenizer, token_pattern=None, lowercase=True,
                               ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True)
    ...

def build_features(kind, feat_set, tr, te, hf_cols):
    """คืน (Xtr, Xte) โดย fit ทุกอย่างจากข้อมูลฝึกของ fold นั้นเท่านั้น"""
    parts_tr, parts_te = [], []
    if feat_set in ("tfidf", "combined"):
        tf = make_tfidf(3000 if kind in ("rf", "hgb", "xgb") else 20000).fit(tr["text_prep"])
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
    if kind in ("hgb", "xgb"):
        Xtr, Xte = Xtr.toarray(), Xte.toarray()
    return Xtr, Xte
```

### เจาะลึกทีละจุดว่าทำไมต้องเขียนแบบนี้!
1. **ทำไมต้องเรียก `build_features()` *ข้างในลูป fold* แทนที่จะทำทีเดียวนอกลูป?**
   - เพราะ TF-IDF มีการคำนวณ **คลังคำศัพท์ (Vocabulary) และค่าน้ำหนัก IDF** และ Scaler มีการคำนวณ **ค่าเฉลี่ย ($\mu$) และ SD ($\sigma$)**
   - ถ้าไป `.fit()` บนข้อมูลทั้ง 2,219 แถวก่อนแบ่ง fold แปลว่าข้อมูลสถิติของฝั่ง `test` แอบรั่วเข้าไปในตัวแปลงฟีเจอร์แล้ว (**Feature Leakage**)
   - โค้ดนี้จึงบังคับ `.fit()` เฉพาะบน **`tr`** (`1,775` แถว) แล้วค่อยเอาตัวแปลงที่จำค่าจาก `tr` มา `.transform(te)` (`444` แถว) เท่านั้น
2. **ฝั่ง Context (`feat_set` = `"tfidf"` หรือ `"combined"`):**
   - `ngram_range=(1, 2)` = เก็บทั้งคำเดี่ยว (unigram เช่น `"โอน"`) และคำคู่ติดกัน (bigram เช่น `"คลิก เลย"`, `"เลย tokurl"`)
   - `min_df=2` = ตัดคำที่โผล่แค่ 1 ข้อความทิ้ง (กันจำคำเฉพาะ/พิมพ์ผิด)
   - `sublinear_tf=True` = ใช้ $1 + \log(\text{tf})$ ลดอิทธิพลของคำที่พิมพ์ซ้ำหลายครั้งในข้อความเดียว
   - `max_features`: `20,000` สำหรับ LR/SVM/NB (ใน Fold 1 ของจริงมีคำที่ผ่านเกณฑ์ `min_df=2` อยู่ **`5,793` คำ**) และจำกัด `3,000` คำสำหรับ RF/XGBoost เพื่อไม่ให้เมทริกซ์ใหญ่เกินไปตอนแตกต้นไม้
3. **ฝั่ง Content (`feat_set` = `"hf"` หรือ `"combined"`):**
   - **`np.log1p(x)`** คือ $\ln(1 + x)$: ช่วยบีบค่าที่เบ้ขวาจัด เช่น `hf_01_char_len` (ความยาวตั้งแต่ 10 ถึง 500+ ตัวอักษร) ให้อยู่ในช่วงที่ใกล้เคียงกันมากขึ้น และไม่พังเมื่อค่าเป็น `0` ($\ln(1+0) = 0$)
   - **`StandardScaler()`** (สำหรับ LR, SVM, RF, XGB): ปรับแต่ละคอลัมน์ให้มีค่าเฉลี่ย 0 และ SD 1 จาก `tr` เท่านั้น
   - **`MinMaxScaler()` + `np.clip(..., 0, None)`** (เฉพาะ `nb` = Multinomial Naive Bayes): เพราะ NB คำนวณความน่าจะเป็นจากค่าไม่ติดลบเท่านั้น หากค่าใน `te` ต่ำกว่า min ของ `tr` อาจหลุดติดลบได้ จึงต้อง `clip` ตัดให้ต่ำสุดเป็น `0`
4. **การต่อเวกเตอร์ (`hstack`) และขนาดเมทริกซ์จริงใน Fold 1:**
   - `hstack(parts_tr).tocsr()` นำคอลัมน์ของ TF-IDF มาวางต่อด้านข้างกับคอลัมน์ของ 25 ฟีเจอร์ (Sparse Matrix รูปแบบ CSR เพื่อประหยัด RAM)
   - ตัวอย่าง **ขนาดจริง (Shape) ใน Fold 1:**
     | ชุดฟีเจอร์ (`feat_set`) | โมเดล (`kind`) | ขนาด `Xtr` (ฝึก) | ขนาด `Xte` (ทดสอบ) | ชนิดเมทริกซ์ |
     |---|---|---|---|---|
     | `tfidf` | `svm` / `lr` / `nb` | `(1775, 5793)` | `(444, 5793)` | `csr_matrix` (sparse) |
     | `hf` | ทุกตัว (ยกเว้น xgb) | `(1775, 25)` | `(444, 25)` | `csr_matrix` |
     | `combined` | `svm` / `lr` / `nb` | `(1775, 5818)` *(5,793 + 25)* | `(444, 5818)` | `csr_matrix` |
     | `combined` | `xgb` | `(1775, 3025)` *(3,000 + 25)* | `(444, 3025)` | `ndarray` (dense `.toarray()`) |

---

## ขั้นที่ 5: ลูปทำซ้ำจนครบทั้ง 5 Fold + การเก็บ OOF + Hold-out Test

อ้างอิงโค้ด: [run_sati_cv.py L175–L200](file:///d:/SATI/run_sati_cv.py#L175-L200)

```python
from sklearn.base import clone
tr_i = np.where(df.split == "train")[0]
te_i = np.where(df.split == "test")[0]

for feat_set in args.feat_sets.split(","):          # วน 3 ชุดฟีเจอร์: tfidf, hf, combined
    results, ho = [], []
    for name, (kind, model) in get_models().items(): # วน 5 โมเดล: LR, NB, SVM, RF, XGBoost
        oof = np.zeros(len(df), dtype=int)           # เตรียมช่องว่างยาว 2,219 ช่องสำหรับเก็บคำทายทุกแถว
        for i, (tr, te) in enumerate(folds, 1):      # วนซ้ำ 5 รอบ: Fold 1 → 2 → 3 → 4 → 5
            Xtr, Xte = build_features(kind, feat_set, df.iloc[tr], df.iloc[te], hf_cols)
            p = clone(model).fit(Xtr, y[tr]).predict(Xte)
            oof[te] = p
            for scope, mask in [("all", np.ones(len(te), bool)), ("real_only", real_mask[te])]:
                r = metrics(y[te][mask], p[mask])
                r.update(feat_set=feat_set, model=name, fold=i, scope=scope, n=int(mask.sum()))
                results.append(r)

        np.save(out / f"oof_{feat_set}_{...}.npy", oof)

        # Hold-out ตามคอลัมน์ split ที่ให้มา (train 1,711 แถว -> test จริง 291 แถว)
        Xtr, Xte = build_features(kind, feat_set, df.iloc[tr_i], df.iloc[te_i], hf_cols)
        p = clone(model).fit(Xtr, y[tr_i]).predict(Xte)
        r = metrics(y[te_i], p)
        tn, fp, fn, tp = confusion_matrix(y[te_i], p).ravel()
        r.update(feat_set=feat_set, model=name, TN=tn, FP=fp, FN=fn, TP=tp)
        ho.append(r)

    pd.DataFrame(results).to_csv(out / f"cv_fold_results_{feat_set}.csv", index=False)
    pd.DataFrame(ho).round(4).to_csv(out / f"holdout_test_{feat_set}.csv", index=False)
```

### แกะทีละกลไกสำคัญในลูป 3 ชั้นนี้

1. **จำนวนรอบการฝึกทั้งหมดใน 1 การรัน:**
   - `3 ชุดฟีเจอร์` × `5 โมเดล` × `5 Fold` = **75 ครั้ง** (สำหรับ 5-Fold CV)
   - บวกอีก `3 ชุดฟีเจอร์` × `5 โมเดล` = **15 ครั้ง** (สำหรับ Hold-out Test)
   - รวมฝึกโมเดลทั้งหมด **90 ครั้ง**

2. **ทำไมต้องใช้ `clone(model)` ทุกรอบ?**
   - `clone(model)` จาก `sklearn.base` สร้างออบเจกต์โมเดล **ใบใหม่เอี่ยมที่ยังไม่เคยผ่านการฝึก** (แต่ก๊อปปี้ hyperparameter เดิม เช่น `C=0.5`, `max_depth=6`)
   - เพื่อรับประกันว่าโมเดลใน Fold 2 จะไม่จำค่าน้ำหนักที่ค้างมาจาก Fold 1 (ทุก fold เริ่มเรียนจากศูนย์ใหม่ 100%)

3. **กลไกการเติม `oof[te] = p` (Out-of-Fold Prediction) ทีละรอบ:**
   - ก่อนเข้าลูป 5 fold เราจองอาเรย์ `oof` ยาว `2,219` ช่องไว้
   - **รอบที่ 1 (Fold 1):** ฝึกด้วย Fold 2–5 (`1,775` แถว) → ทาย Fold 1 (`444` แถว) → เอาคำทาย 444 ตัวไปเสียบลงตำแหน่ง `oof[te_1]`
   - **รอบที่ 2 (Fold 2):** ฝึกด้วย Fold 1,3,4,5 (`1,775` แถว) → ทาย Fold 2 (`444` แถว) → เสียบลง `oof[te_2]`
   - **รอบที่ 3–5:** ทำเหมือนเดิมจนเสียบครบ `oof[te_3]`, `oof[te_4]`, `oof[te_5]`
   - **ผลลัพธ์หลังครบ 5 รอบ:** อาเรย์ `oof` จะถูกเติมเต็มครบทั้ง **2,219 ช่อง** โดยที่ **ทุกแถวถูกทำนายจากโมเดลที่ไม่เคยเห็นแถวนี้ (และไม่เคยเห็น `group_id` ของแถวนี้) ตอนฝึกเลย!**

4. **การวัดผล 2 ขอบเขต (`scope`) ในทุกรอบ:**
   - **`all`:** ใช้ `np.ones(len(te), bool)` → วัดทุกแถวใน test fold (~444 แถว รวมข้อมูลสังเคราะห์ ~152 แถว)
   - **`real_only` (ตัวเลขหลัก):** ใช้ `real_mask[te]` → ตัดแถวสังเคราะห์ทิ้ง เหลือวัดเฉพาะ SMS จริงใน test fold (~290 แถว)
   - ส่ง `y[te][mask]` (เฉลยจริง) และ `p[mask]` (คำทาย) เข้า `metrics()` ([L114–L116](file:///d:/SATI/run_sati_cv.py#L114-L116)) เพื่อคำนวณ Accuracy, Precision, Recall, F1

### ตัวอย่างผลจริงครบทั้ง 5 รอบ (Scope = `real_only`)

#### ก) `TF-IDF` + `Linear SVM` (จาก [cv_fold_results_tfidf.csv](file:///d:/SATI/cv_results_full/cv_fold_results_tfidf.csv))
| Fold | `n` (แถวจริง) | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 292 | 95.55% | 94.84% | 96.71% | 95.77% |
| 2 | 292 | 96.23% | 94.55% | 98.73% | 96.59% |
| 3 | 293 | 95.90% | 96.86% | 95.65% | 96.25% |
| 4 | 291 | 92.10% | 89.94% | 96.20% | 92.97% |
| 5 | 285 | 96.49% | 95.57% | 98.05% | 96.79% |
| **สรุป (Mean ± SD)** | **1,453** | **95.25 ± 1.80%** | **94.35%** | **97.07%** | **95.67 ± 1.56%** |

#### ข) `Combined (TF-IDF + 25 ฟีเจอร์)` + `XGBoost` (จาก [cv_fold_results_combined.csv](file:///d:/SATI/cv_results_full/cv_fold_results_combined.csv))
| Fold | `n` (แถวจริง) | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 292 | 94.86% | 95.36% | 94.74% | 95.05% |
| 2 | 292 | 93.84% | 92.68% | 96.20% | 94.41% |
| 3 | 293 | 95.22% | 96.23% | 95.03% | 95.62% |
| 4 | 291 | 92.44% | 90.48% | 96.20% | 93.25% |
| 5 | 285 | 92.98% | 91.88% | 95.45% | 93.63% |
| **สรุป (Mean ± SD)** | **1,453** | **93.87 ± 1.19%** | **93.32%** | **95.53%** | **94.39 ± 0.98%** |

---

## ขั้นที่ 6: รวมผลและสรุปเป็นตารางสุดท้าย (โหมด `--aggregate`)

อ้างอิงโค้ด: [run_sati_cv.py L135–L155](file:///d:/SATI/run_sati_cv.py#L135-L155)

เมื่อรัน `python run_sati_cv.py --data dataset/sati_dataset_ml_ready_v2.csv --out cv_results_full --aggregate`:

```python
res = pd.concat([pd.read_csv(f) for f in sorted(out.glob("cv_fold_results_*.csv"))])
summ = (res.groupby(["scope", "feat_set", "model"])[["accuracy", "precision", "recall", "f1"]]
        .agg(["mean", "std"]).round(4))
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.reset_index().to_csv(out / "cv_summary.csv", index=False)
```

1. **รวมผล 5 รอบเป็นค่าเฉลี่ย ± SD (`cv_summary.csv`):**
   - จัดกลุ่มตาม `(scope, feat_set, model)` แล้วหา `.mean()` และ `.std()` (pandas ใช้ sample SD, `ddof=1`) ของ 5 fold
   - ตัวอย่าง: ค่า F1 5 รอบ `[95.77, 96.59, 96.25, 92.97, 96.79]` → `f1_mean = 0.9567`, `f1_std = 0.0156`
2. **รวมผล Hold-out (`holdout_test_results.csv`):**
   - รวมผลที่ฝึกบน `split == "train"` (`1,711` แถว) แล้วทดสอบครั้งเดียวบน `split == "test"` (`291` แถวจริง) พร้อมจำนวน `TN, FP, FN, TP`
   - *ข้อสังเกต:* ใน `run_sati_cv.py` ส่วน Hold-out ใช้ `split == "train"` เป็นชุดฝึก (ไม่ได้รวม `val` 217 แถวเข้าไปด้วย) และทดสอบบน `split == "test"`
3. **สร้าง Confusion Matrix และวัดผลรายแหล่งจาก OOF (`L143–L153`):**
   - คัดโมเดลที่ `f1_mean` สูงสุดในกลุ่ม `scope == 'real_only'` และ `feat_set == 'combined'` (ได้ `Linear SVM`)
   - โหลดไฟล์ `oof_combined_Linear_SVM.npy` ที่เก็บคำทายครบทุกแถวไว้ตอนรัน CV
   - ตัดเอาเฉพาะแถวจริง `y[real_mask]` vs `oof[real_mask]` (`1,453` แถว) → สร้าง `confusion_matrix_best_real_only.csv` (`TN=626, FP=44, FN=36, TP=747`)
   - นำ `oof` ไป group ตาม `source_type` → สร้าง `per_source_best.csv` (ดูว่า `public_github`, `real_ocr`, `research_curated`, `augmented_no_source` แต่ละแหล่งแม่นกี่ %)

---

## ขั้นที่ 7: ขยายต่อใน `run_sati_extra.py` (5-Fold ซ้ำ 3 Seeds + Probability)

ใน [run_sati_extra.py](file:///d:/SATI/run_sati_extra.py) ใช้หลักการ 5-Fold เดียวกันทุกประการ แต่เพิ่ม 4 จุดเพื่อตอบคอมเมนต์กรรมการสอบ:

| จุดที่ต่าง | `run_sati_cv.py` | `run_sati_extra.py` |
|---|---|---|
| **การตัดคำ** | ตัดคำข้างใน `make_tfidf` ทุกรอบ | ตัดคำ PyThaiNLP เก็บลง `df["toks"]` **ครั้งเดียวก่อนเข้าลูป** ([L33](file:///d:/SATI/run_sati_extra.py#L33)) เพื่อรันหลาย seed ได้เร็วขึ้น |
| **จำนวนรอบ 5-Fold** | 1 seed (`42`) = 5 รอบ/คู่ | **3 seeds (`42, 7, 2024`) × 5 folds = 15 รอบ/คู่** ([L68–L71](file:///d:/SATI/run_sati_extra.py#L68-L71)) เพื่อยืนยันว่าผลไม่ขึ้นกับการสุ่มครั้งเดียว |
| **ชนิดคำทาย** | `.predict()` → ได้แค่ `0` หรือ `1` | `.predict_proba()[:, 1]` → ได้ค่า **ความน่าจะเป็น `0.00–1.00`** โดยครอบ `CalibratedClassifierCV(cv=3)` ให้ `LinearSVC` ด้วย ([L64](file:///d:/SATI/run_sati_extra.py#L64)) |
| **ผลที่เพิ่มเข้ามา** | Acc, P, R, F1 + Hold-out | เพิ่ม **AUC**, **Brier score**, ตาราง **Calibration 10 ช่วง**, เกณฑ์ **3 สี เขียว/เหลือง/แดง**, **Error Analysis (FN/FP)** และ **Top Features (`lr.coef_`)** |

---

## คำถามเจอบ่อยตอนสอบ (Q&A เตรียมตอบกรรมการ)

1. **Q: 5-Fold ได้โมเดลออกมา 5 ตัว แล้วตอนเอาไปขึ้นระบบจริง (เว็บ/แอป Android) เราเอาตัวไหนไปใช้?**
   - **A:** ไม่ได้เอา 1 ใน 5 ตัวนั้นครับ 5-Fold ใช้เพื่อ **ประเมินความนิ่งของ Dataset และเปรียบเทียบเลือกโมเดล/ชุดฟีเจอร์ที่ดีที่สุด** เท่านั้น พอเลือกโมเดลได้แล้ว เราจะนำข้อมูลฝึกทั้งหมด (เช่น `train` หรือ `train+val`) มา **ฝึกโมเดลสุดท้ายใหม่ 1 ตัว** เพื่อนำไปใช้งานจริง และวัดผลครั้งสุดท้ายบน `test` จริง (291 แถว)
2. **Q: ทำไมไม่ทำ `TfidfVectorizer().fit_transform(df["text_prep"])` ครั้งเดียวนอกลูป จะได้รันเร็วขึ้น?**
   - **A:** ทำไม่ได้ครับ เพราะจะเป็น **Data Leakage** ทันที ค่า IDF และคลังคำศัพท์จะแอบรู้ข้อมูลจากฝั่ง `test` ทำให้คะแนนสูงเกินจริง โค้ดของเราจึงยอมให้ช้าลงนิดหน่อยเพื่อ `.fit()` ใหม่เฉพาะ `tr` ในทุก fold
3. **Q: ทำไม `oof` (Out-of-Fold) ถึงเอามาสร้าง Confusion Matrix ครบทั้ง 1,453 แถวได้โดยไม่รั่ว?**
   - **A:** เพราะแต่ละแถวใน `oof` ถูกทำนายขึ้นในรอบที่แถวนั้น (และทั้ง `group_id` ของมัน) อยู่ในฝั่ง **Test** เสมอ โมเดลที่ทำนายแถวนั้นจึงไม่เคยเห็นแถวนั้นตอนฝึกเลย
4. **Q: ใน `run_sati_cv.py` ข้อมูล 5-Fold ใช้ทั้ง 2,219 แถวเลย แล้วทำไมยังมีส่วน Hold-out (`split=='train'` → `'test'`) แยกอีกที?**
   - **A:** ทำ 2 ชั้นเพื่อความมั่นใจครับ: (1) **5-Fold CV ทั้ง 2,219 แถว** เพื่อดูค่าเฉลี่ย ± SD ว่าทุกส่วนของชุดข้อมูลนิ่งเสมอกันจริงไหม (2) **Hold-out** ตาม `split` ที่กำหนดตายตัว (`train` 1,711 → `test` จริง 291) เพื่อเทียบว่าผลบนชุดแยกตายตัวสอดคล้องกับ 5-Fold CV หรือไม่ (ผลจริง: CV ~95% vs Hold-out ~93–94% สอดคล้องกัน)

---

## วิธีรันซ้ำด้วยตัวเอง

```powershell
# 1) รัน 5-Fold CV ครบ 3 ชุดฟีเจอร์ × 5 โมเดล + Hold-out
python run_sati_cv.py --data dataset/sati_dataset_ml_ready_v2.csv --out cv_results_full

# 2) รวมผลเป็นตารางสรุป, Confusion Matrix และผลรายแหล่ง
python run_sati_cv.py --data dataset/sati_dataset_ml_ready_v2.csv --out cv_results_full --aggregate

# 3) (เสริม) รันซ้ำ 3 seeds + Probability Calibration + Error Analysis + Top Features
python run_sati_extra.py
```
