# สรุปงานสัปดาห์นี้: Dataset SATI พร้อมหรือยัง?

## 0. คำตอบสั้น
| คำถาม | คำตอบ |
|---|---|
| Dataset พร้อม **เทรน/เทส ML** หรือยัง | **พร้อม** ผ่าน 5-Fold Group CV ที่ไม่มี leakage, ผลนิ่ง (SD ≈ 1–2%), CV สอดคล้องกับ hold-out |
| พร้อม **อ้างผลในเล่ม/ตอบกรรมการ** แบบไม่มีช่องโหว่หรือยัง | **ยังไม่สมบูรณ์** เหลือ 4 งาน: Blind Review + Cohen's κ, อัปเดตตัวเลขในเล่ม, เก็บ Normal จริงที่มีลิงก์เพิ่ม, วัด OCR error |

เหตุผลหลักที่ยังไม่สมบูรณ์: label ส่วนใหญ่ยังเป็น `auto_sourced` (1,408) และ `auto_augmented` (766) มีเพียง 45 แถว `needs_second_review` ที่ถูกระบุไว้ ยังไม่มีผู้ติดป้ายคนที่ 2 ยืนยัน ซึ่งเป็นสิ่งที่ อ.จิ๊ก, อ.น้ำฝน ถามในวันสอบ

---

## 1. ภาพรวมก่อน → หลัง

| ตัวชี้วัด | ก่อน (ไฟล์ xlsx → v1) | หลัง (v2.0) | เหตุผล |
|---|---|---|---|
| ไฟล์ | `Dataset Scamer SMS.xlsx` (6 ชีต) → `sati_dataset_cleaned.csv` v1 (5,192 แถว, 9 คอลัมน์) | `sati_dataset_ml_ready_v2.csv` (2,219 แถว, 33 คอลัมน์) | ตัดข้อมูลซ้ำและสังเคราะห์เกินจริง |
| ข้อมูลสังเคราะห์ (`augmented_no_source`) | 3,739 แถว (**72%**) | 766 แถว (**34.5%**) อยู่ใน train เท่านั้น | ลดการพึ่งพาข้อมูลที่ไม่มีแหล่งอ้างอิง |
| ข้อมูลจริงมีที่มา | 1,453 แถว (28%) | 1,453 แถว (**65.5%**) | ข้อมูลจริงครบ ไม่ถูกตัด |
| ข้อความไม่ซ้ำ | 2,395 จาก 5,192 (46%) | ตัดซ้ำตามกลุ่มแล้ว | ป้องกันโมเดลจำข้อความ |
| Leakage (5-fold ด้วย `template_id`) | **19.1%** ของแถว test ยังมีข้อความเกือบเหมือนใน train | **0** กลุ่มข้าม split | ตัวเลขที่ไม่ผ่านการกันรั่วสูงเกินจริง |
| val / test | ปนข้อมูลสังเคราะห์ | **ข้อมูลจริง 100%** (217 / 291 แถว) | วัดผลกับของจริงเท่านั้น |
| สัดส่วนคลาส | scam 53.6% / normal 46.4% | scam 55.6% (1,233) / normal 44.4% (986) | สมดุลพอใช้ ใช้ `class_weight` ชดเชย |
| PII | เบอร์โทรดิบ ~379 แถว, LINE ID ~103 แถวใน `text_masked` | เบอร์โทรดิบ 0 แถว, URL/ตัวเลขหลุด 0 | ขัดกับที่เล่มอ้างว่าปกปิดข้อมูลส่วนบุคคล |
| Features | ไม่มีคอลัมน์ฟีเจอร์ | 25 handcrafted `hf_01–hf_25` (ไม่เป็นศูนย์ทั้งคอลัมน์ 25/25) | ตาม proposal 1.4.2.3 |

> ตัวเลข v1 = 5,192 แถว มาจาก [SATI_dataset_review_and_action_plan.md](file:///d:/SATI/dataset/SATI_dataset_review_and_action_plan.md) ผมไม่ได้ย้อนจำนวนจาก xlsx ถึง v1 ทีละแถว เพราะ changelog เริ่มจากขั้น v1 → v2 เป็นหลัก

---

## 2. ลำดับงาน, เหตุผล และ reference ทุกขั้นตอน

### ขั้น A: วิเคราะห์ requirement และคอมเมนต์สอบ
- **ทำอะไร:** อ่าน `requirement/SATI.pdf` และ [ถอดเสียงสอบproposal.md](file:///d:/SATI/requirement/ถอดเสียงสอบproposal.md) แล้วสกัดข้อกำชับของกรรมการ
- **ทำไม:** เป็นเกณฑ์ว่าอะไรคือ "dataset ที่ดี" ในมุมกรรมการ
- **Reference:** บันทึกถอดเสียงสอบ ช่วงที่ 2 หัวข้อ 1, 3, 4 และช่วงที่ 3

| คอมเมนต์ | ผู้พูด | นำไปสู่งาน |
|---|---|---|
| "เรารู้ได้ไงว่าข้อความนี้หลอกลวงหรือไม่" ต้องมีผู้เชี่ยวชาญ/reference | อ.จิ๊ก, อ.น้ำฝน | guideline + review queue + κ (ขั้น E) |
| ต้องมีคลาส Normal ที่ยืนยันได้ และ Normal ราว 2,000 แถวมาจากมือถือเพื่อน | อ.แป๊ก | ตรวจ label ผิด (ขั้น C) |
| "ต้องใช้ทั้ง Context และ Content ต่อเวกเตอร์กัน" และทดสอบ 3 แบบ | อ.จิ๊ก | ablation ขั้น G |
| % ความเสี่ยงมาจากไหน, 3 ระดับสีกำหนดอย่างไร | อ.จิ๊ก, อ.น้ำฝน | calibration ขั้น H |
| ไปศึกษาการเลือก ML ให้เหมาะกับงาน | อ.น้ำฝน | เทียบ 5 โมเดล ขั้น G |

### ขั้น B: คัดชีตและขอบเขตภาษา (xlsx → v1)
| ก่อน | หลัง | เหตุผล |
|---|---|---|
| xlsx 6 ชีต: `Scam` 2,578, `Real` 2,514, `research Fake` 306, `research Real` 208, `Ref`, `Copy of Sheet3` 3,000 | ใช้ 4 ชีต SMS จริง | ชีต `Copy of Sheet3` เป็นแชทนักศึกษา (Discord, TU Marketplace, LINE, Facebook) คนละโดเมนกับ SMS และมี 3 คลาส ตัดทั้งชีต |
| มีข้อความอังกฤษล้วนและประโยคโครงสร้างอังกฤษ | ตัดออก **337 แถว** (`non_thai_english_only` 306 + `english_dominant_sentence` 31) | proposal ระบุขอบเขต SMS ภาษาไทย และอังกฤษล้วนทำให้โมเดลเรียนลัดจากภาษา (language shortcut) |
| Regex ภาษาไทยนับ `฿` เป็นอักษรไทย (`\u0E3F`) | Regex ใช้เฉพาะอักษรไทยจริง | บั๊กนี้ทำให้ข้อความอังกฤษที่มี `฿` หลุดมา |
| ข้อความซ้ำเป๊ะในคลาสเดียวกัน | ตัด 39 แถว | `exact_duplicate_same_class` |
| OCR พัง, หัวหน้าจอ iOS, บทความที่ไม่ใช่ SMS | ตัด 22 แถว | `garbage_ocr_nonsms_or_placeholder` |
- **Reference:** [cleaning_changelog.csv](file:///d:/SATI/dataset/cleaning_changelog.csv) (3,411 รายการ ทุกแถวระบุ action, reason), [clean_and_verify_dataset.py](file:///d:/SATI/dataset/clean_and_verify_dataset.py), [PROJECT_PROGRESS_SUMMARY.md](file:///d:/SATI/dataset/PROJECT_PROGRESS_SUMMARY.md) หัวข้อ 2

### ขั้น C: แก้ label ผิด (RELABEL 40 แถว)
| การเปลี่ยน | จำนวน | เหตุผล |
|---|---|---|
| Scam → normal | 35 | โปรโมชันหรือบริการทางการจริง (TrueMoney, TrueMoveH, AIS, ลีสซิ่งกสิกรไทย, มูลนิธิรามาธิบดีฯ) `confirmed_official_legit_sms` |
| Real → scam | 5 | เว็บพนัน 2 แถว (`confirmed_gambling_scam`) และดูดวงกินเงิน `*xxx#` 3 แถว (`vas_paid_horoscope_trap`) |
- **ทำไม:** label ผิดทำให้ทั้งการเทรนและการวัดผลเพี้ยน และกรรมการถามเรื่องความถูกต้องของ label
- **กติกา:** กลุ่มดูดวง/ชิงโชคกินเงิน (`*xxx# 3บ./ขค`) จัดเป็น scam ทั้งหมดเพื่อให้สม่ำเสมอ
- **Reference:** changelog (`action = RELABEL`) และ [LABELING_GUIDELINE.md](file:///d:/SATI/dataset/LABELING_GUIDELINE.md)
- **ข้อจำกัด:** การแก้ 40 แถวนี้ทำโดยผู้พัฒนาคนเดียว ยังไม่มี κ ยืนยัน

### ขั้น D: กัน Data Leakage ด้วย `group_id` (หัวใจของ v2.0)
| ก่อน | หลัง |
|---|---|
| `template_id` 2,253 ค่า แต่โครงข้อความต่างกันจริง 1,845 แบบ, 142 โครงกระจายหลาย template (1,067 แถว) | จัดกลุ่มจากโครงข้อความ 1,660 แบบ → รวมคู่ใกล้เคียง 253 คู่ด้วย 4-gram Jaccard ≥ 0.72 (Union-Find) → **1,407 กลุ่ม**, ขัดคลาส 0 |
| val/test มีแถวสังเคราะห์ที่เกือบซ้ำกับข้อมูลใน train | ตัด `augmented_leaks_val_or_test_group` **600 แถว** |
| แถวสังเคราะห์ซ้ำเยอะต่อโครง | จำกัดไม่เกิน 5 แถว/กลุ่ม ตัด `augmented_group_cap_gt_5` **2,373 แถว** |
- **ทำไม:** แบ่งด้วย `template_id` ยังรั่ว 19.1% ผลที่ได้ (97.5% accuracy) จึงสูงเกินจริง เมื่อวัดเฉพาะข้อมูลจริงเหลือ 94.4% และเมื่อเทรนด้วยข้อมูลสังเคราะห์ล้วนแล้วทดสอบกับข้อมูลจริงเหลือ 87.7%
- **Reference (วิธี):**
  - Kapoor & Narayanan (2023), "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns* 4(9)
  - scikit-learn `StratifiedGroupKFold` (เอกสารทางการ)
- **Reference (ข้อมูล):** [SATI_dataset_review_and_action_plan.md](file:///d:/SATI/dataset/SATI_dataset_review_and_action_plan.md) ปัญหา P2, P3 และเฟส 1

### ขั้น E: กำจัด shortcut, ปรับ preprocessing, ปกปิด PII
| ปัญหาที่พบ | ก่อน | หลัง | เหตุผล |
|---|---|---|---|
| `<#>` และ autofill 11 ตัวอักษร | ขึ้นต้นเฉพาะ normal 64 แถว | ตัดออก 67 แถว | โมเดลจะแยกคลาสจากรูปแบบ Android แทนเนื้อหา |
| `category` แยก label ได้ 100% | อยู่ในไฟล์ | อยู่ในรายการห้ามใช้เป็น feature | เป็นการรั่วของคำตอบ |
| `infer_category()` จัด Flash Sale เป็น delivery_alert | บั๊ก | แก้ regex `flash\s*express` | หมวดหมู่ผิดทำให้ review ผิดพลาด |
| เบอร์โทรดิบใน `text` ~379 แถว, LINE ID ~103 แถว | มีอยู่ | 0 / mask เป็น `<LINE_ID>` | PII, ขัดกับเล่ม |
| อีเมลตัดท้าย (`@gm...`), URL เพี้ยนจาก OCR, ชื่อบุคคล | หลุด mask | mask เป็น `<EMAIL>`, `<URL>`, `<NAME>` | ปกปิดข้อมูลส่วนบุคคลครบ |
| `5G` กลายเป็น `<NUMBER>G` | เสียข้อมูล | คง `3G/4G/5G` ไว้ | เป็นคำที่มีความหมาย |
| digit_count/digit_ratio/latin_ratio | คำนวณจากข้อความที่ mask ได้ 0 | คำนวณจากข้อความดิบ ก่อน mask | ฟีเจอร์ไม่เป็นศูนย์ทั้งคอลัมน์ |
- **ใช้ฟังก์ชันเดียวกัน** (`normalize_preprocessing()`) ทั้งตอนเทรนและ inference ตามที่ proposal ระบุว่า "ใช้ขั้นตอนเดียวกัน"
- **Reference:** action plan P5, P7, เฟส 3 และ [README.md](file:///d:/SATI/dataset/README.md)

### ขั้น F: Schema, label guideline, review queue
- **Schema:** เพิ่ม `group_id`, `split`, `dataset_version`, `label_status`, `reviewer`, `evidence_ref` (ไม่มี `sender_id`/`message_date` ในไฟล์ดิบ ให้ทำเป็นกฎแยกตอน inference และเริ่มเก็บในข้อมูลใหม่)
- **Guideline:** [LABELING_GUIDELINE.md](file:///d:/SATI/dataset/LABELING_GUIDELINE.md) ครอบคลุม 5 กรณีกำกวม (โปรโมชันแบรนด์จริงมีลิงก์ย่อ, ชวนกู้จากแอปจริง, บริการสมัครรายข้อความ (VAS), แจ้งพัสดุที่มีลิงก์ ฯลฯ)
- **Review queue:** [review_queue.csv](file:///d:/SATI/dataset/review_queue.csv) 257 แถว (40 แถวย้ายคลาส + แถวกำกวม + สุ่ม stratified 15% ของข้อมูลจริง) พร้อม [compute_kappa.py](file:///d:/SATI/dataset/compute_kappa.py)
- **ทำไม:** กรรมการถามว่า label มาจากไหน ต้องมี annotator คนที่สองและวัดความสอดคล้อง
- **Reference:** Cohen (1960), "A coefficient of agreement for nominal scales", *Educational and Psychological Measurement* 20(1); การตีความค่า κ ตาม Landis & Koch (1977), *Biometrics* 33(1)
- **สถานะ:** ⏳ รอผู้ติดป้ายคนที่ 2 กรอก (งานนี้ผมทำแทนไม่ได้ เพราะ κ ต้องมาจากคนที่ไม่ใช่ผู้ติดป้ายเดิม)

### ขั้น G: ทดสอบ 5-Fold Group CV และเปรียบเทียบโมเดล (ตาม proposal)
- **ทำไม:** พิสูจน์ว่า dataset นิ่งและพร้อมเทรน/เทสจริง
- **วิธี:** Stratified Group 5-Fold บน `group_id`, fit TF-IDF/scaler ใหม่ในแต่ละ fold, วัดเฉพาะข้อมูลจริง, ใช้ PyThaiNLP (newmm) + XGBoost จริง
- **Reference:** proposal หัวข้อ 1.4.2.5, [run_sati_cv.py](file:///d:/SATI/run_sati_cv.py), [run_sati_extra.py](file:///d:/SATI/run_sati_extra.py), รายงาน [SATI_report_proposal_followup.md](file:///d:/SATI/SATI_report_proposal_followup.md)

**ผลเทียบ 3 รูปแบบ (F1 เฉลี่ย 3 seed × 5 fold, ข้อมูลจริง):**
| โมเดล | Context | Content | ต่อเวกเตอร์ |
|---|---|---|---|
| Logistic Regression | 94.91 | 88.22 | 92.59 |
| Linear SVM | 94.95 | 88.34 | 93.96 |
| Multinomial NB | 93.97 | 82.34 | 93.48 |
| Random Forest | 94.73 | 90.92 | 94.10 |
| XGBoost | 92.90 | 90.73 | **94.61** |

**เทียบกับรอบก่อน (baseline) และรอบเต็ม:**
| รอบ | วิธี | ผลหลัก | หมายเหตุ |
|---|---|---|---|
| เล่มเดิม | ไม่กัน leakage | CV F1 97.48%, test 96.43% | สูงเกินจริง (ดูขั้น D) |
| Baseline v2.0 | Naive Bayes แบบ stdlib บน Real Test (N=291) | Context F1 93.42%, Content 85.16%, Combined 93.13% | เป็นการดูทิศทางเท่านั้น |
| 5-Fold รอบเต็ม | PyThaiNLP + 5 โมเดล | F1 94–95% (Context + SVM/LR), 94.6% (Both + XGBoost) | hold-out ดีสุด 94.16% (Combined + XGBoost) |
- **ข้อสรุปสำคัญ:** Content อย่างเดียวด้อยกว่าชัด การต่อเวกเตอร์ช่วยเฉพาะ XGBoost และส่วนต่างของโมเดลอันดับบนอยู่ในช่วง 1 SD ควรเลือกโดยดูความอธิบายได้ด้วย

### ขั้น H: ความเสี่ยง % และเกณฑ์ 3 ระดับ
- **ทำไม:** อ.จิ๊กและอ.น้ำฝนถามว่า % มาจากไหน คำตอบคือ `predict_proba` ของ binary classifier (2 คลาส) และ 3 สีคือ threshold ที่ตั้งภายหลัง (ตามที่ อ.แป๊กอธิบาย)
- **ผลตรวจ calibration (XGBoost, Both, out-of-fold):**

| ช่วง P(scam) | จำนวน | scam จริง |
|---|---|---|
| 0–0.1 | 557 | 2.7% |
| 0.5–0.6 | 15 | 46.7% |
| 0.9–1.0 | 687 | 97.2% |

| ชุดเกณฑ์ | เขียว (scam จริง) | เหลือง | แดง (scam จริง) | แหล่ง |
|---|---|---|---|---|
| 0–39 / 40–79 / 80–100 (Platt, Real Test N=291) | 120 แถว (4.2%) | 29 แถว (48.3%) | 142 แถว (97.2%) | README v2.0 |
| <0.3 / 0.3–0.7 / ≥0.7 (OOF, ข้อมูลจริง) | 629 แถว (3.7%) | 60 แถว (50%) | 764 แถว (95.5%) | งานรอบนี้ |
- **ข้อสรุป:** ทั้งสองชุดให้ข้อสรุปเหมือนกัน คือสีเขียวมี scam ปนน้อย (<4%) สีแดงเกือบทั้งหมดเป็น scam (>95%) และ % เรียงตามความเสี่ยงจริง เกณฑ์ทั้งหมดปรับได้โดยแอดมิน/ผู้ใช้ตามที่ตอบในการสอบ
- **Reference:** Platt (1999), "Probabilistic outputs for support vector machines…", *Advances in Large Margin Classifiers*; scikit-learn `CalibratedClassifierCV`

### ขั้น I: เว็บเอกสารโครงงาน
- สร้าง `docs/` (Next.js + Tailwind + SQLite) สำหรับเก็บเอกสารและ explorer ของ dataset
- **ข้อควรระวัง:** `docs/scripts/seed-db.mjs` ยังอ้างสถิติ v1 (5,192 แถว) ต้องซิงก์เป็น v2.0

---

## 3. เกณฑ์ "พร้อม" และผลที่ได้
| เกณฑ์ | วิธีพิสูจน์ | ผล | ผ่าน |
|---|---|---|---|
| ไม่มี leakage ข้ามชุด | `group_id` overlap + `assert` ใน CV | 0 | ✅ |
| val/test เป็นข้อมูลจริงล้วน | นับ `source_type` | 217 / 291 จริง 100% | ✅ |
| ไม่มี PII | ตรวจ regex ใน `text` และ `text_masked` | 0 หลุด | ✅ |
| ผลนิ่งข้าม fold/seed | SD ของ F1 | 1.0–2.0% | ✅ |
| CV สอดคล้องกับ hold-out | เทียบ CV กับ test จริง | 95.3% vs 93–94% | ✅ |
| ผลไม่สูงเกินจริง | เทียบกับเล่มเดิม | ลดจาก 97.5% เหลือ ~95% หลังกัน leakage | ✅ |
| สัญญาณแยกคลาสมีจริง | AUC, Content-only ยังได้ 88–91% | AUC 0.98–0.99 | ✅ |
| Label ยืนยันโดยบุคคลที่สอง | Cohen's κ | ยังไม่ได้วัด | ❌ |
| ตัวเลขในเล่มตรงกับไฟล์ | เทียบ `SATI.pdf` | ยังไม่ได้อัปเดต | ❌ |
| ครอบคลุม Normal ที่มีลิงก์จริง | ดู FP ของ `public_github` (~92.5–93%) | ยังขาด | ❌ |
| วัด OCR error (`real_ocr` 229 แถว) | CER/WER 30–50 ภาพ | ยังไม่ได้ทำ | ❌ |

## 4. สิ่งที่ต้องทำต่อ (เรียงตามความสำคัญ)
1. **Blind Review + Cohen's κ** บน `review_queue.csv` โดยคนที่สอง แล้วรัน `python -X utf8 dataset/compute_kappa.py` ควรได้ κ ≥ 0.6 เป็นอย่างน้อย
2. **อัปเดต `SATI.pdf`:** 2,219 แถว (จริง 1,453), อธิบายข้อมูล augmented + ผล ablation, ตั้ง Scam = Positive ในหัวข้อ 2.1.9, แทนตัวเลข 96.43%/97.48% ด้วยผล Group CV
3. **เก็บ Normal จริงที่มีลิงก์ (แบรนด์/ขนส่ง)** และชุดทดสอบภายนอกตามเวลา เพื่อลด FP และปิดช่องโหว่ URL shortcut
4. **วัด OCR error** ของ Typhoon OCR
5. **Nested CV ปรับ hyperparameter** และเลือกโมเดลสุดท้าย + ยืนยัน threshold 3 ระดับ
6. ซิงก์ `seed-db.mjs` ให้ใช้ v2.0

## 5. ข้อจำกัดของสรุปนี้
- ตัวเลขขั้น B–F ยกมาจากเอกสารและ changelog ของโปรเจกต์ (ผมตรวจตัวเลขใน changelog และไฟล์ ml_ready ตรงกัน แต่ไม่ได้รันสคริปต์ [clean_and_verify_dataset.py](file:///d:/SATI/dataset/clean_and_verify_dataset.py) ซ้ำ)
- ตัวเลขขั้น G–H มาจากการรันจริงรอบนี้ (ผลดิบใน `cv_results_full/`, `cv_results_extra/`)
- การอ้างอิงเชิงวิชาการ (Cohen 1960, Landis & Koch 1977, Platt 1999, Kapoor & Narayanan 2023) ผมอ้างจากความจำ ยังไม่ได้ตรวจเลขหน้า/ฉบับกับต้นฉบับ ควรเช็คก่อนใส่ในเล่ม
