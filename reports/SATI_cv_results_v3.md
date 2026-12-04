# SATI: ผล Stratified Group 5-Fold Cross-Validation บน Dataset v3.0 (สมดุล 50/50)

## 1. โครงสร้างโฟลเดอร์ชุดข้อมูลแต่ละเวอร์ชัน (`dataset/`)

| เวอร์ชัน | โฟลเดอร์ | ไฟล์ CSV หลัก | จำนวนแถว | สัดส่วน Normal : Scam |
|---|---|---|---:|---|
| **ver1** | `dataset/ver1/` | `sati_dataset_v1.csv` | 5,192 | 2,408 : 2,784 (46.4% : 53.6%) |
| **ver2** | `dataset/ver2/` | `sati_dataset_ml_ready_v2.csv`, `sati_dataset_cleaned.csv`, `cleaning_changelog.csv`, `review_queue.csv` | 2,219 | 986 : 1,233 (44.4% : 55.6%) |
| **ver3** | `dataset/ver3/` | `sati_dataset_ml_ready_v3.csv`, `sati_dataset_cleaned_v3.csv`, `cleaning_changelog_v3.csv`, `review_queue_v3.csv` | **2,046** | **1,023 : 1,023 (50.0% : 50.0%)** |

สคริปต์สร้างชุดข้อมูล v3.0: `dataset/build_dataset_v3.py` (Deterministic `RANDOM_SEED = 42`)

---

## 2. รายละเอียดชุดข้อมูล v3.0 (Exact 50/50 + Zero Leakage)

ใช้เกณฑ์ทำความสะอาด, ปกปิด PII, ตัด `<#>`/autofill, สกัด 25 Handcrafted Features ก่อน Masking และจัดกลุ่ม `group_id` (4-gram Jaccard ≥ 0.72) เหมือน v2.0 ทุกประการ แล้วทำ **Group-Aware Stratified Balancing** ให้สมดุล **50.00% / 50.00%** ครบทุกมิติโดยคงข้อมูลจริงของ Normal ไว้ครบ 100% (670 แถว) และคง `real_ocr` ของ Scam ไว้ครบ 100% (108 แถว):

| ส่วนของชุดข้อมูล | จำนวนรวม | Normal (`0`) | Scam (`1`) | สัดส่วน Scam | กลุ่มซ้อนทับข้าม split |
|---|---:|---:|---:|---:|---:|
| **รวมทั้งหมด (`all`)** | **2,046** | **1,023** | **1,023** | **50.00%** | **0** |
| **ข้อมูลจริงล้วน (`real_only`)** | **1,340** | **670** | **670** | **50.00%** | **0** |
| **ข้อมูลสังเคราะห์ (`augmented_no_source`, เฉพาะ `train`)** | **706** | **353** | **353** | **50.00%** | **0** |
| `train` (Real 872 + Aug 706) | 1,578 | 789 | 789 | 50.00% | 0 |
| `val` (100% Real) | 200 | 100 | 100 | 50.00% | 0 |
| `test` (100% Real) | 268 | 134 | 134 | 50.00% | 0 |

แยกตามแหล่งที่มา (`source_type`):
- `real_ocr`: Normal 121 | Scam 108 (รวม 229)
- `public_github`: Normal 385 | Scam 390 (รวม 775)
- `research_curated`: Normal 164 | Scam 172 (รวม 336)
- `augmented_no_source`: Normal 353 | Scam 353 (รวม 706)

---

## 3. ผล Stratified Group 5-Fold Cross-Validation (`cv_results_v3/`)

รันด้วย pipeline จริงเต็มรูปแบบ: **PyThaiNLP `newmm` word 1–2gram** + **XGBoost** (ไม่มีกลุ่ม `group_id` รั่วข้าม fold)

### องค์ประกอบแต่ละ Fold (`cv_results_v3/fold_composition.csv`)

| Fold | Train N | Test N | Test Scam % | Test Real N | Test Groups |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,636 | 410 | 50.0% | 274 | 255 |
| 2 | 1,637 | 409 | 50.1% | 266 | 254 |
| 3 | 1,637 | 409 | 49.9% | 266 | 254 |
| 4 | 1,637 | 409 | 49.9% | 265 | 255 |
| 5 | 1,637 | 409 | 50.1% | 269 | 254 |

### ผลหลัก `real_only` (1 Seed × 5 Folds, ค่าเฉลี่ย ± SD) — `cv_results_v3/cv_summary.csv`

| ชุดฟีเจอร์ | โมเดล | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| **TF-IDF (`tfidf`)** | **Linear SVM** | **94.78% ± 1.42%** | 93.24% | 96.58% | **94.87% ± 1.38%** |
| TF-IDF (`tfidf`) | Random Forest | 94.40% ± 1.09% | 93.20% | 95.82% | 94.48% ± 1.02% |
| TF-IDF (`tfidf`) | Logistic Regression | 94.18% ± 1.37% | 92.31% | 96.41% | 94.31% ± 1.28% |
| TF-IDF (`tfidf`) | XGBoost | 92.38% ± 2.33% | 91.66% | 93.30% | 92.46% ± 2.24% |
| TF-IDF (`tfidf`) | Multinomial NB | 92.01% ± 2.06% | 90.62% | 93.75% | 92.15% ± 1.96% |
| **Combined (`tfidf + hf`)** | **XGBoost** | **93.80% ± 1.08%** | **93.61%** | **94.02%** | **93.81% ± 1.10%** |
| Combined (`tfidf + hf`) | Linear SVM | 93.74% ± 1.35% | 93.52% | 94.07% | 93.77% ± 1.22% |
| Combined (`tfidf + hf`) | Random Forest | 93.50% ± 1.81% | 93.20% | 93.88% | 93.53% ± 1.76% |
| Combined (`tfidf + hf`) | Multinomial NB | 92.08% ± 1.38% | 89.97% | 94.77% | 92.29% ± 1.31% |
| Combined (`tfidf + hf`) | Logistic Regression | 91.57% ± 2.34% | 91.57% | 91.68% | 91.60% ± 2.25% |
| Handcrafted 25 (`hf`) | XGBoost | 89.56% ± 1.90% | 90.20% | 88.84% | 89.51% ± 1.73% |
| Handcrafted 25 (`hf`) | Random Forest | 89.48% ± 1.74% | 90.92% | 87.79% | 89.32% ± 1.56% |
| Handcrafted 25 (`hf`) | Linear SVM | 86.64% ± 1.97% | 86.85% | 86.47% | 86.62% ± 1.89% |
| Handcrafted 25 (`hf`) | Logistic Regression | 86.64% ± 2.44% | 87.17% | 86.03% | 86.55% ± 2.41% |
| Handcrafted 25 (`hf`) | Multinomial NB | 81.62% ± 2.93% | 79.39% | 85.52% | 82.28% ± 2.84% |

### Confusion Matrix รวมทุก Fold (`real_only`, `N = 1,340`, Best Combined = XGBoost)

|  | ทายว่า Normal | ทายว่า Scam |
|---|---:|---:|
| **จริงคือ Normal (670)** | **627** | 43 |
| **จริงคือ Scam (670)** | 40 | **630** |

ความแม่นยำรายแหล่งที่มา (Best Combined = XGBoost): `research_curated` 96.43%, `augmented_no_source` 95.33%, `real_ocr` 93.45%, `public_github` 92.77%

### ผล Hold-out บนชุด Test จริง 50/50 (`N = 268`: Normal 134 / Scam 134) — `cv_results_v3/holdout_test_results.csv`

| ชุดฟีเจอร์ | โมเดล | Accuracy | Precision | Recall | F1 | FP / FN |
|---|---|---:|---:|---:|---:|---:|
| **TF-IDF (`tfidf`)** | **Linear SVM** | **94.78%** | **94.12%** | **95.52%** | **94.81%** | **8 / 6** |
| TF-IDF (`tfidf`) | Logistic Regression | 93.28% | 92.03% | 94.78% | 93.38% | 11 / 7 |
| TF-IDF (`tfidf`) | Random Forest | 92.54% | 92.54% | 92.54% | 92.54% | 10 / 10 |
| Combined (`tfidf + hf`) | Multinomial NB | 92.16% | 89.51% | 95.52% | 92.42% | 15 / 6 |
| Combined (`tfidf + hf`) | Linear SVM | 92.16% | 93.80% | 90.30% | 92.02% | 8 / 13 |
| Combined (`tfidf + hf`) | Random Forest | 91.04% | 92.31% | 89.55% | 90.91% | 10 / 14 |
| Combined (`tfidf + hf`) | XGBoost | 90.30% | 89.71% | 91.04% | 90.37% | 14 / 12 |

---

## 4. ผลวิเคราะห์เพิ่มเติม 3 Seeds × 5 Folds (`cv_results_v3_extra/`) เทียบกับ v2.0

| ชุดฟีเจอร์ | โมเดล | v2.0 F1 ± SD (44.4/55.6) | **v3.0 F1 ± SD (50/50)** | **v3.0 Acc** | **v3.0 ROC-AUC** | **v3.0 Brier** |
|---|---|---:|---:|---:|---:|---:|
| **Context (TF-IDF)** | **Linear SVM** | 94.95% ± 1.62% | **95.09% ± 1.08%** | **94.97%** | **0.9868** | **0.0416** |
| Context (TF-IDF) | Logistic Regression | 94.91% ± 1.52% | 94.55% ± 1.42% | 94.45% | 0.9858 | 0.0663 |
| Context (TF-IDF) | Random Forest | 94.73% ± 1.17% | 93.81% ± 0.97% | 93.73% | 0.9825 | 0.0668 |
| **Both (Context+Content)** | **XGBoost** | 94.61% ± 1.39% | **93.34% ± 1.58%** | **93.33%** | **0.9773** | **0.0520** |
| Both (Context+Content) | Random Forest | 94.10% ± 1.09% | 93.19% ± 1.32% | 93.15% | 0.9801 | 0.0637 |
| Both (Context+Content) | Linear SVM | 93.96% ± 1.48% | 93.12% ± 1.48% | 93.03% | 0.9776 | 0.0536 |
| Content (25 HF) | Random Forest | 90.92% ± 1.49% | 89.57% ± 1.30% | 89.68% | 0.9589 | 0.0780 |

### การแบ่งระดับความเสี่ยง 3 สี (Best Both = XGBoost, OOF เฉลี่ย 3 seeds บน `real_only` 1,340 แถว)
- เกณฑ์ **Green < 0.20 / Yellow 0.20–0.80 / Red ≥ 0.80**:
  - **Green**: 618 แถว (Scam จริง **3.2%**)
  - **Yellow**: 115 แถว (Scam จริง **59.1%**)
  - **Red**: 607 แถว (Scam จริง **95.9%**)
- เกณฑ์ **Green < 0.30 / Yellow 0.30–0.70 / Red ≥ 0.70**:
  - **Green**: 634 แถว (Scam จริง **3.6%**)
  - **Yellow**: 66 แถว (Scam จริง **59.1%**)
  - **Red**: 640 แถว (Scam จริง **95.0%**)

## 5. ข้อสังเกตสำคัญจาก v3.0 (50/50)
1. **ความสมดุลระหว่าง FP และ FN ดีขึ้นชัดเจน**: บน `real_only` (670 Normal / 670 Scam) ได้ FP = 43, FN = 40 (ใกล้เคียงกันมาก) และไม่มีความเอนเอียงจาก prior ของคลาส Scam ที่เคยมากกว่า (55.6% ใน v2.0)
2. **Linear SVM (TF-IDF) บน 3-seed × 5-fold ทำได้ดีกว่าเดิมและเสถียรกว่าเดิม**: F1 เพิ่มจาก `94.95% ± 1.62%` เป็น **`95.09% ± 1.08%`** (Accuracy `94.97%`, AUC `0.9868`, Brier `0.0416`)
3. **Combined (TF-IDF + 25 HF) ที่ดีที่สุดคือ XGBoost** (`F1 = 93.81% ± 1.10%` ใน 5-fold หลัก และ `93.34% ± 1.58%` ใน 3-seed × 5-fold, `real_ocr` accuracy เพิ่มเป็น `94.32%`)
