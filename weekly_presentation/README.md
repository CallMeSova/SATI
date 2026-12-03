# SATI: งานประจำสัปดาห์ (โฟลเดอร์สำหรับนำเสนออาจารย์ที่ปรึกษา)

## เปิดอะไรก่อน
| ไฟล์/โฟลเดอร์ | คืออะไร |
|---|---|
| `SATI_weekly_slides.pptx` | **สไลด์นำเสนอฉบับล่าสุด 24 หน้า** (นำเสนอหลัก 17 หน้า + ภาคผนวกเก็บไว้อ่าน 7 หน้า: ค่าชี้วัด F1, ศัพท์สถิติ 10 คำ, ฟีเจอร์ทั้งหมด TF-IDF+25 ตัว, โครงสร้าง `run_sati_cv.py` / `run_sati_extra.py`, คอลัมน์นอกเหนือ 25 Handcrafted, และเจาะลึก `split` / `source_type`) |
| `preview/` | ภาพ PNG ของแต่ละสไลด์ครบ 24 หน้า (ดูเร็วโดยไม่ต้องเปิด PowerPoint) |
| `charts/` | กราฟและแผนภาพ 17 รูปที่ใช้ในสไลด์ (รวม `15_non_hf_columns.png`, `16_split_and_source_detail.png`) |
| `build_slides.py` | สคริปต์สร้างกราฟและสไลด์จากผลจริงใน `results/` (ถ้ารันผลใหม่ สั่ง `python build_slides.py` เพื่ออัปเดตสไลด์) |
| `reports/` | รายงานและคู่มืออ่านทบทวน 6 ฉบับ (`SATI_weekly_summary_dataset_readiness.md`, `SATI_report_proposal_followup.md`, `SATI_cv_results.md`, `5fold_explained.md`, `metrics_and_terms_guide.md`, `features_and_scripts_guide.md`) |
| `results/` | ผลดิบที่รันจริง: `cv_results_full/` (ตามหัวข้อ 1.4.2.5 ของ proposal), `cv_results_extra/` (วิเคราะห์ตามคอมเมนต์สอบ) และ `cv_results_v1/` (รันเทียบชุดข้อมูลเก่า v1 5,192 แถว) |
| `dataset_docs/` | เอกสารและไฟล์ dataset v2.0 (README, guideline, changelog, review queue, ไฟล์ ml_ready) |
| `scripts/` | สคริปต์ทั้งหมดที่ใช้ |

## `run_sati_cv.py` คืออะไร
**สคริปต์ทดสอบ 5-Fold Cross-Validation ตาม proposal** (`scripts/run_sati_cv.py`)

ทำอะไร:
1. อ่าน `sati_dataset_ml_ready_v2.csv`
2. แบ่งข้อมูลแบบ **Stratified Group 5-Fold** ตาม `group_id` (ข้อความที่เกือบเหมือนกันอยู่ fold เดียวกัน และสัดส่วน scam/normal เท่ากันทุก fold)
3. สร้างฟีเจอร์ 3 ชุด: **TF-IDF** (ตัดคำด้วย PyThaiNLP, 1–2 gram), **Handcrafted 25 ตัว** และ **รวมกัน**
4. ฝึกและทดสอบ **5 โมเดล** ตาม proposal: Logistic Regression, Multinomial NB, Linear SVM, Random Forest, XGBoost
5. fit TF-IDF/scaler ใหม่ในแต่ละ fold จากข้อมูลฝึกของ fold นั้นเท่านั้น (กัน leakage)
6. รายงาน Accuracy / Precision / Recall / F1 แบบ `real_only` (วัดเฉพาะข้อมูลจริง) และ `all` (รวมสังเคราะห์) พร้อม hold-out บน test จริง 291 แถว
7. `--aggregate` รวมผลเป็นตารางสรุป, confusion matrix และความแม่นแยกตามแหล่งข้อมูล

ผลลัพธ์ในโฟลเดอร์ `--out` (เช่น `results/cv_results_full/`): `cv_summary.csv`, `holdout_test_results.csv`, `fold_composition.csv`, `confusion_matrix_best_real_only.csv`, `per_source_best.csv`

```bash
pip install pandas scikit-learn pythainlp xgboost
python scripts/run_sati_cv.py --data dataset_docs/sati_dataset_ml_ready_v2.csv --out cv_results_full
python scripts/run_sati_cv.py --data dataset_docs/sati_dataset_ml_ready_v2.csv --out cv_results_full --aggregate
```
คำตอบเรื่อง: "dataset นิ่งและพร้อมเทรนไหม" ใช้สคริปต์นี้

## `run_sati_extra.py` คืออะไร
**สคริปต์วิเคราะห์เพิ่มตามคอมเมนต์ของกรรมการสอบ** (`scripts/run_sati_extra.py`) ใช้ `prep()` จาก `run_sati_cv.py` ต้องรันจากโฟลเดอร์โปรเจกต์ที่มี `dataset/sati_dataset_ml_ready_v2.csv`

ทำอะไร:
1. **Context vs Content vs ต่อเวกเตอร์** (คอมเมนต์ อ.จิ๊ก) ทดสอบ 3 แบบ × 5 โมเดล
2. **รันซ้ำ 3 seed** (42, 7, 2024) × 5 fold เพื่อดูความนิ่ง และรายงาน F1, AUC, Brier score
3. **Probability → % ความเสี่ยง → 3 ระดับสี** (คำถามเรื่อง % มาจากไหน) รวมตาราง calibration และเกณฑ์เขียว/เหลือง/แดงหลายชุด
4. **Error analysis**: ข้อความที่ทายผิดมากสุด (FN/FP) และความแม่นแยกตามแหล่งข้อมูล
5. **Top features** ของ Logistic Regression เพื่ออธิบายว่าโมเดลทายจากคำ/ฟีเจอร์อะไร

ผลลัพธ์ใน `cv_results_extra/`: `summary_real_only.csv`, `cv_all_folds.csv`, `calibration_bins.csv`, `risk_levels.csv`, `top_false_negative.csv`, `top_false_positive.csv`, `per_source.csv`, `top_features_lr.csv`, `meta.json`

```bash
python scripts/run_sati_extra.py
```

## `run_sati_v1_compare.py` คืออะไร
**สคริปต์รันเทียบ Dataset เก่า v1 (5,192 แถว)** (`scripts/run_sati_v1_compare.py`) ดึงข้อมูลชุดเก่าจาก `docs/data/sati_docs.db` มารัน Context / Content / ต่อเวกเตอร์ ครบ 5 โมเดล × 3 seed × 5 fold แบบเดียวกับ `run_sati_extra.py` เพื่อสร้างกราฟเปรียบเทียบ **v1 (เก่า) vs v2.0 (ปัจจุบัน)** ในสไลด์หน้า 11 (ผลดิบอยู่ใน `results/cv_results_v1/`)

## ต่างกันอย่างไร (สรุป)
| | `run_sati_cv.py` | `run_sati_extra.py` |
|---|---|---|
| ตอบคำถาม | Dataset นิ่ง/ไม่รั่ว ผลเป็นอย่างไรตาม proposal | คอมเมนต์สอบ: Context+Content, % ความเสี่ยง, เลือกโมเดล |
| จำนวน seed | 1 | 3 |
| ผลหลัก | F1/Acc ต่อโมเดล + hold-out | F1/AUC + calibration + error analysis + top features |

## ข้อจำกัด
- label ส่วนใหญ่ยังเป็น `auto_sourced`/`auto_augmented` ยังไม่มีผู้ติดป้ายคนที่ 2 (Cohen's κ ยังไม่ได้วัด)
- ตัวเลขขั้นการคลีนข้อมูล (ก่อน v2.0) ยกมาจาก `dataset_docs/` และ changelog ไม่ได้รันสคริปต์ `clean_and_verify_dataset.py` ซ้ำ
- สคริปต์ใน `scripts/` อ้าง path แบบโปรเจกต์เดิม (`dataset/...`) ถ้าจะรันในโฟลเดอร์นี้ให้ระบุ `--data` เอง
