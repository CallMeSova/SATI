# SATI: ผล Stratified Group 5-Fold Cross-Validation บน Dataset v4.0 (รวมข้อมูลใหม่ 2 ไฟล์)

## 1. ภาพรวมชุดข้อมูล v4.0 (`dataset/ver4/`)

รวมไฟล์ดิบต้นฉบับ 3 ไฟล์ (`Dataset Scamer SMS.xlsx` + `data_5_12_2026.csv` + `sms by nice - smsByNice.csv`) ผ่าน [normalize_and_merge_new_data.py](../dataset/scripts/normalize_and_merge_new_data.py) (`RANDOM_SEED = 42`, Zero Group/Skeleton Leakage):

| ไฟล์ | จำนวนแถว | Normal (`0`) | Scam (`1`) | Real-only | Split (`train / val / test`) |
|---|---:|---:|---:|---:|---|
| `v4_new.csv` | 241 | 231 | 10 | 241 | เฉพาะ 2 ไฟล์ใหม่ |
| `v4_full.csv` | 2,415 | 1,173 | 1,242 | 1,689 (897:792) | `1,824 / 254 / 337` |
| **`v4_balanced.csv`** | **2,196** | **1,098 (50%)** | **1,098 (50%)** | **1,584 (792:792)** | **`1,642 / 238 / 316`** (50/50 ทุก split) |

---

## 2. ผล Stratified Group 5-Fold CV (`real_only`, `seed=42`, PyThaiNLP `newmm` + XGBoost)

### 2.1 `v4_balanced.csv` (`N_real = 1,584`, 50/50) — `results/ver4/cv_5fold/cv_summary.csv`

| ชุดฟีเจอร์ | โมเดล | Accuracy | Precision | Recall | F1 ± SD | เทียบ `v3` F1 |
|---|---|---:|---:|---:|---:|---:|
| **TF-IDF (`tfidf`)** | **Linear SVM** | **95.51% ± 1.60%** | **94.90%** | **96.33%** | **95.59% ± 1.42%** | **+0.72%** |
| TF-IDF (`tfidf`) | Logistic Regression | 94.69% ± 1.65% | 93.64% | 96.07% | 94.81% ± 1.45% | +0.50% |
| TF-IDF (`tfidf`) | Random Forest | 94.44% ± 1.62% | 93.23% | 95.96% | 94.56% ± 1.39% | +0.08% |
| TF-IDF (`tfidf`) | Multinomial NB | 93.49% ± 1.06% | 92.53% | 94.80% | 93.61% ± 0.76% | +1.46% |
| TF-IDF (`tfidf`) | XGBoost | 92.16% ± 1.79% | 91.52% | 93.08% | 92.27% ± 1.56% | -0.19% |
| **Combined (`tfidf + hf`)** | **XGBoost** | **94.31% ± 1.22%** | **93.82%** | **94.95%** | **94.38% ± 1.07%** | **+0.57%** |
| Combined (`tfidf + hf`) | Linear SVM | 94.32% ± 0.63% | 93.78% | 94.95% | 94.35% ± 0.67% | +0.58% |
| Combined (`tfidf + hf`) | Multinomial NB | 93.62% ± 1.86% | 91.70% | 96.09% | 93.82% ± 1.58% | +1.53% |
| Combined (`tfidf + hf`) | Random Forest | 93.61% ± 1.88% | 93.02% | 94.46% | 93.71% ± 1.72% | +0.18% |
| Combined (`tfidf + hf`) | Logistic Regression | 92.11% ± 0.85% | 91.91% | 92.45% | 92.13% ± 0.86% | +0.53% |
| **Handcrafted 25 (`hf`)** | **Random Forest** | **91.29% ± 1.70%** | **92.92%** | 89.48% | **91.12% ± 1.80%** | **+1.80%** |
| Handcrafted 25 (`hf`) | XGBoost | 90.78% ± 1.53% | 90.93% | 90.64% | 90.77% ± 1.53% | +1.26% |
| Handcrafted 25 (`hf`) | Linear SVM | 88.58% ± 2.25% | 88.73% | 88.38% | 88.51% ± 2.54% | +1.89% |
| Handcrafted 25 (`hf`) | Logistic Regression | 88.45% ± 2.16% | 88.60% | 88.25% | 88.38% ± 2.50% | +1.83% |
| Handcrafted 25 (`hf`) | Multinomial NB | 81.83% ± 1.49% | 79.55% | 85.76% | 82.51% ± 1.42% | +0.23% |

- **Confusion Matrix (Best Combined = XGBoost, `real_only`, `N = 1,584`)**: `TN = 742`, `FP = 50`, `FN = 40`, `TP = 752`
- **Accuracy รายแหล่งที่มา (Best Combined = XGBoost)**:
  - `research_curated` (`428`): **96.96%**
  - `real_sms_export` (`82`, จาก `smsByNice`): **96.34%**
  - `real_ocr` (`279`, รวม `data_5_12_2026`): **94.98%** (เพิ่มจาก `93.45%` ใน `v3`)
  - `augmented_no_source` (`612`): **94.61%**
  - `public_github` (`795`): **92.45%**

### 2.2 `v4_full.csv` (`N_real = 1,689`, ไม่ตัดบาลานซ์) — `results/ver4/cv_5fold_full/cv_summary.csv`

| ชุดฟีเจอร์ | โมเดล | Accuracy | Precision | Recall | F1 ± SD |
|---|---|---:|---:|---:|---:|
| **TF-IDF (`tfidf`)** | **Linear SVM** | **96.27% ± 0.65%** | **95.30%** | **96.85%** | **96.06% ± 0.63%** |
| TF-IDF (`tfidf`) | Logistic Regression | 95.15% ± 1.15% | 93.73% | 96.11% | 94.90% ± 1.15% |
| TF-IDF (`tfidf`) | Random Forest | 94.72% ± 1.06% | 93.48% | 95.45% | 94.44% ± 1.11% |
| **Combined (`tfidf + hf`)** | **XGBoost** | **94.74% ± 0.62%** | **93.78%** | **95.09%** | **94.42% ± 0.72%** |
| Combined (`tfidf + hf`) | Linear SVM | 94.55% ± 1.44% | 93.44% | 95.07% | 94.24% ± 1.48% |
| Handcrafted 25 (`hf`) | Random Forest | 91.53% ± 0.67% | 91.77% | 90.03% | 90.88% ± 0.82% |

- **Confusion Matrix (Best Combined = XGBoost, `real_only`, `N = 1,689`)**: `TN = 847`, `FP = 50`, `FN = 39`, `TP = 753`
- **Accuracy รายแหล่งที่มา**: `research_curated` `97.43%`, `augmented_no_source` `97.25%`, `real_sms_export` `96.82%` (`N=157`), `real_ocr` `95.15%` (`N=309`), `public_github` `92.70%` (`N=795`)

---

## 3. ผล Hold-out Test (`train → test`, ข้อมูลจริง 100%, ค่า Default ก่อนจูน)

### `v4_balanced.csv` (`N = 316`: Normal 158 / Scam 158)
| ชุดฟีเจอร์ | โมเดล | Accuracy | Precision | Recall | F1 | FP / FN |
|---|---|---:|---:|---:|---:|---:|
| **TF-IDF** | **Linear SVM** | **94.62%** | **93.79%** | 95.57% | **94.67%** | **10 / 7** |
| TF-IDF | Random Forest | 93.99% | 91.62% | **96.84%** | 94.15% | 14 / 5 |
| TF-IDF | Logistic Regression | 93.35% | 91.02% | 96.20% | 93.54% | 15 / 6 |
| **Combined** | **Linear SVM** | **94.30%** | 93.21% | **95.57%** | **94.38%** | **11 / 7** |
| Combined | Random Forest | 94.30% | 93.75% | 94.94% | 94.34% | 10 / 8 |
| Combined | XGBoost | 93.04% | **94.16%** | 91.77% | 92.95% | 9 / 13 |

### `v4_full.csv` (`N = 337`: Normal 179 / Scam 158)
- `TF-IDF + Linear SVM`: Acc `93.47%`, F1 `93.21%` (`FP = 15 / FN = 7`)
- `TF-IDF + Random Forest`: Acc `92.88%`, F1 `92.68%` (`FP = 18 / FN = 6`)
- `Combined + Linear SVM`: Acc `92.28%`, F1 `91.98%` (`FP = 17 / FN = 9`)

> **ข้อสังเกต:** บน Hold-out test, `v4_balanced` (50/50) ลด False Positive ได้ดีกว่า `v4_full` อย่างชัดเจน (`10` vs `15` สำหรับ TF-IDF SVM และ `11` vs `17` สำหรับ Combined SVM) เพราะ `train` ของ `v4_full` มีสัดส่วน Scam สูงกว่า (Normal 859 : Scam 965)

---

## 4. ผล 3 Seeds × 5 Folds (`v4_balanced.csv`, `real_only`, `N = 1,584`) — เทียบ `v3`

| ชุดฟีเจอร์ | โมเดล | `v3` F1 ± SD | **`v4` F1 ± SD** | **`v4` Acc** | **`v4` ROC-AUC** | **`v4` Brier** |
|---|---|---:|---:|---:|---:|---:|
| **Context (TF-IDF)** | **Linear SVM** | 95.09% ± 1.08% | **95.32% ± 1.11%** | **95.22%** | **0.9889** | **0.0372** |
| Context (TF-IDF) | Logistic Regression | 94.55% ± 1.42% | 94.59% ± 1.18% | 94.49% | 0.9879 | 0.0608 |
| Context (TF-IDF) | Random Forest | 93.81% ± 0.97% | **94.43% ± 1.20%** | 94.33% | 0.9849 | 0.0616 |
| Context (TF-IDF) | Multinomial NB | — | 94.02% ± 1.00% | 93.94% | 0.9870 | 0.0455 |
| **Both (Combined)** | **XGBoost** | 93.34% ± 1.58% | **94.19% ± 1.60%** | **94.16%** | **0.9799** | **0.0480** |
| Both (Combined) | Random Forest | 93.19% ± 1.32% | **93.98% ± 1.40%** | 93.91% | **0.9835** | 0.0588 |
| Both (Combined) | Multinomial NB | — | 93.91% ± 1.22% | 93.75% | 0.9832 | 0.0495 |
| Both (Combined) | Linear SVM | 93.12% ± 1.48% | **93.65% ± 1.05%** | 93.62% | 0.9814 | 0.0482 |
| **Content (25 HF)** | **XGBoost** | — | **91.01% ± 1.22%** | 91.05% | 0.9646 | 0.0727 |
| Content (25 HF) | Random Forest | 89.57% ± 1.30% | **90.88% ± 1.81%** | 91.03% | 0.9667 | 0.0696 |

### เกณฑ์ความเสี่ยง 3 สี (Best Both = XGBoost, OOF เฉลี่ย 3 seeds, `N = 1,584`)
- **Green `< 0.20` / Yellow `0.20–0.80` / Red `≥ 0.80`**:
  - Green: `731` แถว (Scam จริง **3.1%**) | Yellow: `116` แถว (Scam **51.7%**) | Red: `737` แถว (Scam จริง **96.2%**)
- **Green `< 0.30` / Yellow `0.30–0.70` / Red `≥ 0.70`**:
  - Green: `750` แถว (Scam จริง **3.5%**) | Yellow: `70` แถว (Scam **51.4%**) | Red: `764` แถว (Scam จริง **95.5%**)
