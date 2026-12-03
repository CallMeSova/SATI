# คู่มือฟีเจอร์ทั้งหมดและโครงสร้างโค้ด `run_sati_cv.py` / `run_sati_extra.py`

เอกสารนี้สรุปฟีเจอร์ทั้งหมดที่ส่งเข้าโมเดล ML ในโครงงาน SATI และอธิบายการทำงานของแต่ละฟังก์ชัน (method) ใน [run_sati_cv.py](file:///d:/SATI/run_sati_cv.py) และ [run_sati_extra.py](file:///d:/SATI/run_sati_extra.py) ว่าสกัดอะไร ดึงฟีเจอร์ตรงไหน และป้องกัน Data Leakage อย่างไร

---

## ส่วนที่ 1: ฟีเจอร์ทั้งหมดที่นำไปใช้เทส (`sati_dataset_ml_ready_v2.csv`)

ไฟล์อินพุตมี `2,219` แถว × `33` คอลัมน์ แต่คอลัมน์ที่นำเข้าโมเดลมีเพียง **2 กลุ่มหลัก** (ส่วนคอลัมน์อื่น เช่น `id`, `group_id`, `split`, `source_type`, `label_status`, `dataset_version` ใช้สำหรับแบ่งชุดและตรวจสอบเท่านั้น **ห้ามใช้เป็นฟีเจอร์ X เด็ดขาด**)

### 1.1 ฝั่ง Context — TF-IDF คำภาษาไทย (`6,858` ฟีเจอร์จริงทั้งชุด)
* **คอลัมน์ต้นทาง:** `text_masked` (ข้อความที่ผ่านการตัด `<#>`/autofill และแทนที่ PII ด้วยแท็กมาตรฐานแล้ว)
* **การเตรียมแท็กก่อนตัดคำ (`prep()`):** แปลงแท็กที่มีเครื่องหมาย `<...>` ให้เป็นคำเดียวไม่ให้ตัวตัดคำฉีกขาด:
  * `<URL>` → `tokurl`, `<PHONE>` → `tokphone`, `<OTP>` → `tokotp`, `<ACCOUNT>` → `tokaccount`, `<EMAIL>` → `tokemail`, `<NUMBER>` → `toknum`, `<LINE_ID>` → `toklineid`, `<NAME>` / `<n>` → `tokname`
* **การตัดคำและแปลงเป็นเวกเตอร์:**
  * ตัดคำภาษาไทยด้วย `PyThaiNLP` (`engine="newmm"`, `keep_whitespace=False`)
  * สร้าง `TfidfVectorizer` แบบ **unigram + bigram (`ngram_range=(1, 2)`)**, `min_df=2`, `sublinear_tf=True`
  * `max_features`: `20,000` สำหรับ Logistic Regression / Linear SVM / Multinomial NB และ `3,000` สำหรับ Random Forest / XGBoost (เพื่อลดขนาด dense matrix และกัน overfit บนต้นไม้)
  * **สำคัญ:** TF-IDF ถูก `.fit()` ใหม่ทุก fold จากข้อมูล `train` ของรอบนั้นเท่านั้น

### 1.2 ฝั่ง Content — 25 Handcrafted Features (`hf_01`–`hf_25`)
* **สกัดที่ไหนและเมื่อไร:** สกัดไว้ล่วงหน้าใน [clean_and_verify_dataset.py](file:///d:/SATI/dataset/clean_and_verify_dataset.py#L250-L289) ด้วยฟังก์ชัน `extract_handcrafted_25(raw_norm_text)` **จากข้อความดิบหลังตัด `<#>`/autofill แต่ก่อนทำ Masking** เพื่อให้ค่าตัวเลข ลิงก์ เบอร์โทร และอัตราส่วนตัวอักษรแม่นยำไม่กลายเป็น 0
* **การปรับสเกลก่อนเข้าโมเดล (ทำใหม่ทุก fold เฉพาะฝั่ง `train`):**
  1. แปลง `np.log1p(x)` เพื่อลดความเบ้ของค่านับ (เช่น ความยาวข้อความ หรือจำนวนตัวเลขที่สูงมาก)
  2. ใช้ `StandardScaler()` สำหรับ LR / SVM / RF / XGBoost และใช้ `MinMaxScaler()` + `np.clip(..., 0, None)` สำหรับ Multinomial NB (เพราะ Naive Bayes รับค่าติดลบไม่ได้)

#### รายการครบทั้ง 25 ฟีเจอร์

| รหัสคอลัมน์ | กลุ่ม | ชนิดค่า | ความหมาย / ตัวอย่างคำที่นับ |
|---|---|---|---|
| `hf_01_char_len` | โครงสร้าง | จำนวนเต็ม | ความยาวข้อความทั้งหมด (จำนวนตัวอักษร) |
| `hf_02_thai_ratio` | โครงสร้าง | 0.0–1.0 | สัดส่วนอักษรภาษาไทยต่อความยาวข้อความ |
| `hf_03_digit_count` | โครงสร้าง | จำนวนเต็ม | จำนวนตัวเลข `0–9` ทั้งหมดในข้อความดิบ |
| `hf_04_digit_ratio` | โครงสร้าง | 0.0–1.0 | สัดส่วนตัวเลขต่อความยาวข้อความ |
| `hf_05_latin_ratio` | โครงสร้าง | 0.0–1.0 | สัดส่วนอักษรภาษาอังกฤษ (`A–Z`, `a–z`) |
| `hf_15_excl_count` | โครงสร้าง | จำนวนเต็ม | จำนวนเครื่องหมายตกใจ (`!`) |
| `hf_16_quest_count` | โครงสร้าง | จำนวนเต็ม | จำนวนเครื่องหมายคำถาม (`?`) |
| `hf_06_url_count` | ช่องทาง/ต้องสงสัย | จำนวนเต็ม | จำนวน URL ทั้งหมด (`max(url ปกติ, url หลบซ่อน)`, ไม่นับโดเมนอีเมล) |
| `hf_07_has_short_url` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มีลิงก์ย่อหรือไม่ (เช่น `bit.ly`, `lin.ee`, `tinyurl`) |
| `hf_08_has_obfuscated_url` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มีลิงก์เพี้ยน/เว้นวรรคหลบตรวจหรือไม่ (เช่น `https:// `, `http:/`) |
| `hf_09_has_phone` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มีหมายเลขโทรศัพท์ในข้อความหรือไม่ |
| `hf_10_has_line_id` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มี LINE ID หรือ LINE OA handle หรือไม่ |
| `hf_11_has_email` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มีที่อยู่อีเมลหรือไม่ |
| `hf_12_has_otp` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มีคำหรือรูปแบบรหัส OTP หรือไม่ |
| `hf_13_has_account` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มีคำ/รูปแบบเลขบัญชีธนาคารหรือไม่ |
| `hf_14_has_ussd` | ช่องทาง/ต้องสงสัย | 0 หรือ 1 | มีรหัสกด USSD (`*xxx#`) หรือไม่ |
| `hf_17_kw_urgency` | คำพฤติกรรม | จำนวนคำ | เร่งด่วน: ด่วน, ทันที, รีบ, วันนี้เท่านั้น, ภายใน, จะถูกระงับ, หมดเขต |
| `hf_18_kw_threat` | คำพฤติกรรม | จำนวนคำ | ข่มขู่: ระงับ, อายัด, บุกรุก, คดี, กฎหมาย, ผิดปกติ, ค้างชำระ, ปรับ, ตกค้าง |
| `hf_19_kw_action` | คำพฤติกรรม | จำนวนคำ | ชวนกด/ทำ: คลิก, กด, แอดไลน์, ติดต่อ, ลงทะเบียน, ยืนยัน, สมัคร, ทักแชท, รับสิทธิ์ |
| `hf_20_kw_money` | คำพฤติกรรม | จำนวนคำ | การเงิน: บาท, เงิน, โอน, ยอด, ชำระ, คืนเงิน, ดอกเบี้ย, ค่าธรรมเนียม, เครดิต, รายได้ |
| `hf_21_kw_reward` | คำพฤติกรรม | จำนวนคำ | ล่อรางวัล: รางวัล, ฟรี, โบนัส, โชคดี, แจก, ส่วนลด, ของขวัญ, ทองคำ, คูปอง, รับสูงสุด |
| `hf_22_kw_gambling` | คำพฤติกรรม | จำนวนคำ | พนัน: สล็อต, บาคาร่า, พนัน, เครดิตฟรี, แตกง่าย, คาสิโน, เดิมพัน, หวย, slot, casino, ufa, pg |
| `hf_23_kw_loan_job` | คำพฤติกรรม | จำนวนคำ | กู้เงิน/งานเสริม: กู้, สินเชื่อ, วงเงิน, ไม่เช็คบูโร, อนุมัติ, ปิดหนี้, งานเสริม, พาร์ทไทม์, ทำงานที่บ้าน |
| `hf_24_kw_bank_gov` | คำพฤติกรรม | จำนวนคำ | อ้างธนาคาร/รัฐ: ธนาคาร, กสิกร, ไทยพาณิชย์, กรุงไทย, kbank, scb, การไฟฟ้า, กฟภ, สรรพากร, ตำรวจ, ศาล, m-flow ฯลฯ |
| `hf_25_kw_vas_cred` | คำพฤติกรรม | จำนวนคำ | ดูดวงกินเงิน/ขอรหัส: บ./ขค, บ./วัน, บ./sms, ดูดวง, ดวงรายวัน, ดวงรวย, รหัสผ่าน, ข้อมูลส่วนตัว, บัตรประชาชน, password, pin |

---

## ส่วนที่ 2: อธิบาย `run_sati_cv.py` ทีละ Method

ไฟล์ [run_sati_cv.py](file:///d:/SATI/run_sati_cv.py) ใช้ทดสอบ **Stratified Group 5-Fold CV + Hold-out Test** ตาม proposal หัวข้อ 1.4.2.5

| Method / ส่วนโค้ด | บรรทัด | หน้าที่และการทำงาน |
|---|---|---|
| `prep(text)` | [L58–L61](file:///d:/SATI/run_sati_cv.py#L58-L61) | แปลง placeholder (`<URL>` → `tokurl` ฯลฯ) และยุบช่องว่างซ้ำ เพื่อให้ตัวตัดคำมองแท็กเป็น 1 คำสมบูรณ์ |
| `thai_tokenizer(text)` | [L64–L65](file:///d:/SATI/run_sati_cv.py#L64-L65) | เรียก `pythainlp.tokenize.word_tokenize(text, engine="newmm", keep_whitespace=False)` ตัดคำภาษาไทย |
| `make_tfidf(max_features)` | [L68–L73](file:///d:/SATI/run_sati_cv.py#L68-L73) | สร้าง `TfidfVectorizer` ที่ใช้ `thai_tokenizer` (`ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`) หากเครื่องไม่มี PyThaiNLP จะสลับเป็น `char_wb` (2–4 gram) อัตโนมัติ |
| `get_models()` | [L76–L90](file:///d:/SATI/run_sati_cv.py#L76-L90) | คืน dict โมเดลทั้ง 5 ตัว: `LogisticRegression(C=2, balanced)`, `MultinomialNB(alpha=0.3)`, `LinearSVC(C=0.5, balanced)`, `RandomForestClassifier(200 trees, balanced)`, `XGBClassifier(300 trees, depth=6, lr=0.1)` (มี fallback เป็น HistGradientBoosting) |
| **`build_features(kind, feat_set, tr, te, hf_cols)`** | [L93–L111](file:///d:/SATI/run_sati_cv.py#L93-L111) | **จุดสกัดและดึงฟีเจอร์หลัก (กัน leakage):**<br>1. ถ้า `feat_set` เป็น `tfidf` หรือ `combined`: เรียก `make_tfidf(...).fit(tr["text_prep"])` เฉพาะ train แล้ว `.transform()` ทั้ง train/test<br>2. ถ้า `feat_set` เป็น `hf` หรือ `combined`: ดึง `tr[hf_cols]` และ `te[hf_cols]` → ทำ `np.log1p()` → fit `StandardScaler` (หรือ `MinMaxScaler` สำหรับ NB) บน `tr` แล้ว transform `te`<br>3. นำเมทริกซ์มาต่อกันด้วย `scipy.sparse.hstack(parts).tocsr()` (แปลงเป็น dense `.toarray()` สำหรับ XGBoost/HGB) |
| `metrics(y, p)` | [L114–L116](file:///d:/SATI/run_sati_cv.py#L114-L116) | คำนวณ `accuracy`, `precision`, `recall`, `f1` (Scam = Positive) |
| `main()` — โหมดรัน CV | [L119–L200](file:///d:/SATI/run_sati_cv.py#L119-L200) | 1. โหลด CSV, เรียก `prep()` ใส่ `text_prep`, ดึง `hf_cols` (คอลัมน์ขึ้นต้น `hf_`)<br>2. แบ่ง 5-Fold ด้วย `StratifiedGroupKFold(5, seed=42)` ตาม `group_id` + `assert` กันกลุ่มรั่วข้าม fold<br>3. วนลูป `feat_set` × `model` × 5 fold → เรียก `build_features()` → `clone(model).fit().predict()` → เก็บ OOF และวัดผลทั้ง `all` กับ `real_only`<br>4. ฝึกโมเดลบน `split == "train"` แล้ววัด Hold-out บน `split == "test"` (291 แถวจริง) |
| `main()` — โหมด `--aggregate` | [L135–L155](file:///d:/SATI/run_sati_cv.py#L135-L155) | รวมไฟล์รายชุดฟีเจอร์เป็น `cv_summary.csv` (ค่าเฉลี่ย ± SD), `holdout_test_results.csv`, โหลด `oof_*.npy` ของโมเดล `combined` ที่ดีสุดมาสร้าง `confusion_matrix_best_real_only.csv` และ `per_source_best.csv` |

---

## ส่วนที่ 3: อธิบาย `run_sati_extra.py` ทีละส่วน (และจุดต่างจาก `run_sati_cv.py`)

ไฟล์ [run_sati_extra.py](file:///d:/SATI/run_sati_extra.py) สร้างขึ้นเพื่อตอบคอมเมนต์กรรมการสอบ proposal โดยเฉพาะ (Context vs Content vs ต่อเวกเตอร์ ซ้ำ 3 seeds, ค่า % ความเสี่ยง 3 สี, Error Analysis และ Top Features)

| Method / ส่วนโค้ด | บรรทัด | หน้าที่และการทำงาน |
|---|---|---|
| โหลดข้อมูล & ตัดคำล่วงหน้า | [L28–L37](file:///d:/SATI/run_sati_extra.py#L28-L37) | นำเข้า `prep()` จาก `run_sati_cv.py`, แปลง placeholder แล้วตัดคำด้วย PyThaiNLP `newmm` เก็บเป็นลิสต์คำในคอลัมน์ `df["toks"]` **ครั้งเดียว** (เพราะต้องรันซ้ำ 3 seeds × 5 folds จึงไม่ตัดคำซ้ำทุก fold) และดึง `hf_cols` (`hf_*`) |
| `tfidf(kind)` | [L40–L43](file:///d:/SATI/run_sati_extra.py#L40-L43) | สร้าง `TfidfVectorizer` โดยตั้ง `tokenizer=ident, preprocessor=ident` เพื่อรับลิสต์คำจาก `df["toks"]` โดยตรง (`ngram_range=(1, 2)`, `min_df=2`, `3000` สำหรับ RF/XGB, `20000` สำหรับตัวอื่น) |
| **`feats(kind, fs, tr, te)`** | [L46–L58](file:///d:/SATI/run_sati_extra.py#L46-L58) | ทำงานเหมือน `build_features()` ของ `run_sati_cv.py` คือ fit TF-IDF เฉพาะ `tr["toks"]` + ดึง `tr/te[hf_cols]` ทำ `log1p` & Scale เฉพาะ `tr` แล้ว `hstack()` ต่อเวกเตอร์สำหรับชุด `context` / `content` / `both` |
| `MODELS` & ลูป 3 Seeds | [L61–L90](file:///d:/SATI/run_sati_extra.py#L61-L90) | **จุดต่างสำคัญ:** ครอบ `LinearSVC` ด้วย `CalibratedClassifierCV(..., cv=3)` เพื่อให้ทุกโมเดลเรียก `.predict_proba(B)[:, 1]` ได้ → รัน 3 seeds (`42, 7, 2024`) × 5 folds = 15 รอบ/คู่ → วัดเฉพาะ `real_only` และเพิ่ม **`roc_auc_score`** กับ **`brier_score_loss`** ลง `summary_real_only.csv` |
| วิเคราะห์ Calibration & 3 ระดับสี | [L92–L109](file:///d:/SATI/run_sati_extra.py#L92-L109) | เลือกโมเดล `both` ที่ F1 สูงสุด (`XGBoost`), เฉลี่ย OOF probability ข้าม 3 seed → ทดสอบคู่ threshold เขียว/เหลือง/แดง 6 แบบ (`risk_levels.csv`) และแบ่ง 10 ช่วงทีละ 0.1 ดูอัตรา Scam จริง (`calibration_bins.csv`) |
| Error Analysis | [L111–L120](file:///d:/SATI/run_sati_extra.py#L111-L120) | คัด 15 ข้อความ Scam ที่ได้ prob ต่ำสุด (`top_false_negative.csv`) และ 15 ข้อความ Normal ที่ได้ prob สูงสุด (`top_false_positive.csv`) พร้อมสรุปความแม่นรายแหล่งข้อมูล (`per_source.csv`) |
| Top Features & Metadata | [L122–L130](file:///d:/SATI/run_sati_extra.py#L122-L130) | ฝึก Logistic Regression บนชุด `both` ทั้งชุด แล้วดึงน้ำหนัก `lr.coef_[0]` เรียง 15 ฟีเจอร์ที่ดันไปทาง Normal มากสุด และ 15 ฟีเจอร์ที่ดันไปทาง Scam มากสุด (`top_features_lr.csv`) พร้อมบันทึกจำนวนฟีเจอร์จริงลง `meta.json` (`n_tfidf=6858`, `n_hf=25`) |

---

## ส่วนที่ 4: คอลัมน์ทั้งหมดที่ไม่ได้อยู่ใน 25 Handcrafted (`ml_ready_v2` 8 คอลัมน์ + ไฟล์เต็ม 7 คอลัมน์)

### 4.1 8 คอลัมน์ใน `sati_dataset_ml_ready_v2.csv`
| ชื่อคอลัมน์ | บทบาทใน ML | ค่าที่รับได้ใน v2.0 | เหตุผลที่มีคอลัมน์นี้ |
|---|---|---|---|
| `text_masked` | **ฟีเจอร์ X** | ข้อความแทนที่ PII เป็นแท็ก (`1,723` ค่าไม่ซ้ำ) | นำไปตัดคำ PyThaiNLP + สร้าง TF-IDF (ฝั่ง Context) |
| `label` | **คำตอบ `y`** | `0` = normal (`986`), `1` = scam (`1,233`) | เฉลยสำหรับฝึกและวัดผลโมเดล (`Scam = Positive`) |
| `split` | **ห้ามเป็น X** | `train` (`1,711`), `val` (`217`), `test` (`291`) | แบ่งหน้าที่แต่ละแถวอย่างเด็ดขาด (ฝึก / ปรับจูน / สอบจริง) |
| `group_id` | **ห้ามเป็น X** | `GRP_xxxxxxxxxx` (`1,407` กลุ่ม) | รวมข้อความคล้ายกัน (4-gram Jaccard ≥ 0.72) ให้อยู่ฝั่งเดียวกัน กัน Data Leakage |
| `source_type` | **ห้ามเป็น X** | `public_github` (`796`), `research_curated` (`428`), `real_ocr` (`229`), `augmented_no_source` (`766`) | แยกข้อมูลจริง (`1,453`) ออกจากสังเคราะห์ (`766`) เพื่อวัดผล `real_only` และวิเคราะห์รายแหล่ง |
| `label_status` | **ห้ามเป็น X** | `auto_sourced` (`1,408`), `auto_augmented` (`766`), `needs_second_review` (`45`) | ติดตามสถานะการตรวจป้ายกำกับ (`45` แถวรอผู้ติดป้ายคนที่ 2 ตรวจ) |
| `id` | **ห้ามเป็น X** | `SMS_00001` – `SMS_02219` | รหัสประจำแถว ใช้ตามรอย Error Analysis และอ้างอิงใน `review_queue.csv` |
| `dataset_version` | **ห้ามเป็น X** | `v2.0` (ทุกแถว) | ระบุรุ่นข้อมูลให้ผลการทดลองทำซ้ำได้ตรงกัน |

### 4.2 `train` / `val` / `test` ในคอลัมน์ `split` คืออะไร?
* **`train` (`1,711` แถว = จริง `945` + สังเคราะห์ `766`):** ชุดฝึกสอน (เหมือนหนังสือเรียน/แบบฝึกหัด) — ใช้ฝึกโมเดล, `.fit()` TF-IDF และ `.fit()` Scaler ข้อมูลสังเคราะห์ทั้งหมดถูกจำกัดให้อยู่เฉพาะชุดนี้
* **`val` (`217` แถว = ข้อมูลจริง 100%):** ชุดตรวจสอบ/ปรับจูน (เหมือนข้อสอบซ้อม) — ใช้ปรับ Hyperparameter, เปรียบเทียบเลือกโมเดล และทำ Probability Calibration
* **`test` (`291` แถว = ข้อมูลจริง 100%):** ชุดสอบจริงครั้งสุดท้าย (Hold-out เหมือนข้อสอบปลายภาค) — กันไว้ห้ามแตะตอนพัฒนา ใช้วัดผลครั้งเดียวตอนจบเพื่อยืนยันว่าไม่ Overfit

### 4.3 อีก 7 คอลัมน์ที่มีเฉพาะในไฟล์เต็ม `sati_dataset_cleaned.csv` (`40` คอลัมน์ — ห้ามใช้เป็นฟีเจอร์ X)
* `text` (ข้อความอ่านง่ายที่ปกปิด PII แล้ว), `label_name` (`scam`/`normal`), `category` (`15` หมวดย่อย — แยกคลาสได้ 100% ห้ามเข้าโมเดลเด็ดขาด), `template_id` (รหัสเทมเพลตรอบ v1), `source_ref` (ชีต+แถวต้นฉบับใน xlsx), `reviewer` (`source_original` / `none_synthetic` / `audit_v1_pending_2nd`), `evidence_ref` (ชื่อไฟล์ภาพ/หลักฐานอ้างอิง)

