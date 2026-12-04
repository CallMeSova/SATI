# SATI (ver.3): รายงานผลจูน Hyperparameter บน `val` และวัดผลครั้งสุดท้ายบน `test`

## 1. กติกาการทดลอง (Zero Data Leakage)
- ชุดข้อมูล: `dataset/ver3/sati_dataset_ml_ready_v3.csv` (สมดุล 50/50 ครบทุก split และ `group_id` ซ้อนทับ = `0`)
  - **`train`**: `1,578` แถว (Normal `789` / Scam `789`) — ใช้ฝึกและ fit TF-IDF / Scaler เท่านั้น
  - **`val`**: `200` แถว (Normal `100` / Scam `100`, ข้อมูลจริง 100%) — **ใช้จูน Hyperparameter (`540` trials) และตรวจเกณฑ์ 3 สี**
  - **`test`**: `268` แถว (Normal `134` / Scam `134`, ข้อมูลจริง 100%) — **ไม่แตะตอนจูน ใช้วัดผลครั้งสุดท้ายครั้งเดียว**
- สคริปต์: `run_sati_tune_val.py` | ผลดิบทั้งหมดอยู่ใน `cv_results_v3_tuned/`

---

## 2. ค่า Hyperparameter ที่ดีที่สุดจากชุด `val` (`N = 200`)

| ชุดฟีเจอร์ | โมเดล | Trials | `val` F1 เดิม | **`val` F1 หลังจูน** | เพิ่มขึ้น | ค่า Hyperparameter ที่ดีที่สุด |
|---|---|---:|---:|---:|---:|---|
| **TF-IDF** | **Random Forest** | 36 | 92.08% | **93.20%** | +1.12% | `max_features='log2', n_estimators=200, max_depth=None, min_samples_leaf=1` |
| TF-IDF | Linear SVM | 36 | 91.09% | 92.08% | +0.99% | `C=0.3, loss='hinge', class_weight='balanced'` |
| TF-IDF | XGBoost | 72 | 90.45% | 92.08% | +1.63% | `n_estimators=150, max_depth=5, lr=0.1, subsample=1.0, colsample=1.0` |
| TF-IDF | Multinomial NB | 20 | 91.00% | 92.00% | +1.00% | `alpha=0.01, fit_prior=True` |
| TF-IDF | Logistic Regression | 16 | 91.09% | 91.63% | +0.54% | `C=20.0, class_weight='balanced'` |
| **Combined** | **Random Forest** | 36 | 92.00% | **93.07%** | +1.07% | `max_features='log2', n_estimators=200, max_depth=None, min_samples_leaf=1` |
| Combined | Linear SVM | 36 | 90.91% | 91.28% | +0.37% | `C=5.0, loss='squared_hinge', class_weight='balanced'` |
| Combined | Logistic Regression | 16 | 87.96% | 91.28% | **+3.32%** | `C=20.0, class_weight='balanced'` |
| Combined | Multinomial NB | 20 | 89.66% | 91.00% | +1.34% | `alpha=0.01, fit_prior=True` |
| Combined | XGBoost | 72 | 87.96% | 90.36% | +2.40% | `n_estimators=150, max_depth=5, lr=0.2, subsample=0.8, colsample=0.8` |
| **HF 25** | **XGBoost** | 72 | 81.63% | **86.15%** | **+4.52%** | `n_estimators=500, max_depth=3, lr=0.1, subsample=0.8, colsample=0.8` |
| HF 25 | Random Forest | 36 | 82.35% | 82.98% | +0.63% | `max_depth=20, max_features='sqrt', n_estimators=200` |
| HF 25 | Linear SVM | 36 | 80.00% | 81.48% | +1.48% | `C=0.05, loss='hinge', class_weight='balanced'` |
| HF 25 | Logistic Regression | 16 | 79.14% | 80.85% | +1.71% | `C=0.5, class_weight='balanced'` |
| HF 25 | Multinomial NB | 20 | 79.81% | 80.38% | +0.58% | `alpha=0.8, fit_prior=True` |

---

## 3. ผลสอบจริงบน `test` ที่ไม่เคยแตะ (`N = 268`: Normal 134 / Scam 134)

เทียบ 3 แบบ: **Default (`train→test`)** vs **Tuned (`train→test`)** vs **Tuned Refit (`train+val→test`)**

| ชุดฟีเจอร์ | โมเดล | Default F1 | Tuned F1 (`train`) | **Refit F1 (`train+val`)** | Refit Acc | Refit AUC | Refit FP / FN |
|---|---|---:|---:|---:|---:|---:|---:|
| **TF-IDF** | **Logistic Regression** | 93.38% | 93.73% | **95.56%** *(+2.18%)* | **95.52%** | **0.9884** | **7 / 5** |
| **TF-IDF** | **Random Forest** | 93.18% | 92.91% | **95.31%** *(+2.13%)* | **95.15%** | **0.9883** | **11 / 2** |
| TF-IDF | Linear SVM | 94.81% | 93.86% | 94.20% | 94.03% | 0.9864 | 12 / 4 |
| TF-IDF | Multinomial NB | 91.18% | 91.58% | 91.18% | 91.04% | 0.9835 | 14 / 10 |
| TF-IDF | XGBoost | 89.71% | 89.55% | 89.47% | 89.55% | 0.9670 | 13 / 15 |
| **Combined** | **Linear SVM** | 92.02% | **93.63%** *(+1.61%)* | **94.74%** *(+2.72%)* | **94.78%** | **0.9874** | **6 / 8** |
| **Combined** | **Random Forest** | 91.67% | **93.58%** *(+1.91%)* | **94.38%** *(+2.71%)* | **94.40%** | **0.9846** | **7 / 8** |
| **Combined** | **Logistic Regression** | 89.31% | **91.73%** *(+2.42%)* | **94.34%** *(+5.03%)* | **94.40%** | **0.9855** | **6 / 9** |
| Combined | Multinomial NB | 93.09% | 91.58% | 91.51% | 91.42% | 0.9860 | 13 / 10 |
| Combined | XGBoost | 91.11% | 89.63% | 90.77% | 90.67% | 0.9734 | 14 / 11 |
| **HF 25** | **Random Forest** | 86.25% | 85.93% | **87.64%** *(+1.39%)* | 87.69% | 0.9498 | 16 / 17 |
| HF 25 | XGBoost | 84.87% | **86.25%** *(+1.38%)* | **86.89%** *(+2.02%)* | 86.94% | 0.9470 | 17 / 18 |
| HF 25 | Linear SVM | 81.92% | **83.58%** *(+1.66%)* | **83.90%** *(+1.98%)* | 83.96% | 0.8945 | 21 / 22 |
| HF 25 | Logistic Regression | 82.53% | 82.22% | 82.96% | 82.84% | 0.9015 | 24 / 22 |
| HF 25 | Multinomial NB | 76.60% | 77.03% | 77.30% | 76.12% | 0.7960 | 39 / 25 |

---

## 4. เกณฑ์ความเสี่ยง 3 สี (0.20 / 0.80) หลัง Calibrate บนโมเดลที่ชนะ `val` (Random Forest)

| ชุดฟีเจอร์ | ชุดทดสอบ | ROC-AUC | Brier | เขียว (`<20%`) | เหลือง (`20–80%`) | แดง (`≥80%`) |
|---|---|---:|---:|---|---|---|
| **TF-IDF (RF)** | `val` (`train→val`) | 0.9736 | 0.0604 | 74 แถว (Scam **1.4%**) | 42 แถว (Scam 45.2%) | 84 แถว (Scam **95.2%**) |
| **TF-IDF (RF)** | `test` (`train+val→test`) | **0.9866** | **0.0460** | 104 แถว (Scam **1.0%**) | 45 แถว (Scam 42.2%) | 119 แถว (Scam **95.8%**) |
| **Combined (RF)** | `val` (`train→val`) | 0.9723 | 0.0633 | 84 แถว (Scam **2.4%**) | 29 แถว (Scam 58.6%) | 87 แถว (Scam **93.1%**) |
| **Combined (RF)** | `test` (`train+val→test`) | **0.9833** | **0.0497** | 109 แถว (Scam **0.9%**) | 38 แถว (Scam 44.7%) | 121 แถว (Scam **95.9%**) |

---

## 5. ข้อค้นพบสำคัญจากการจูนด้วย `val`
1. **ชุด Combined (`TF-IDF + 25 HF`) ดีขึ้นชัดเจนมากหลังจูน**: ก่อนจูนค่า default (`C=2.0`, `C=0.5`, `max_features='sqrt'`) กดน้ำหนักแรงเกินไปสำหรับเวกเตอร์ผสม พอจูน `C=5.0` (SVM), `C=20.0` (LR) และ `max_features='log2'` (RF) คะแนนบน `test` พุ่งขึ้นถึง **`94.34%–94.74%`** (+2.7% ถึง +5.0%!) จนเกือบเท่า `TF-IDF` ล้วนแล้ว
2. **สถิติใหม่บน `test` จริง 268 แถว**: หลัง Refit `train+val → test` ได้ **Logistic Regression (TF-IDF, `C=20`) F1 = `95.56%`** (FP=7, FN=5, Brier=`0.0407`) และ **Random Forest (TF-IDF, `max_features='log2'`) F1 = `95.31%`** โดย **หลุด Scam แค่ 2 แถวจาก 134 แถว (Recall 98.51%!)**
3. **บทเรียนสำคัญเรื่อง Overfitting `val`**: `XGBoost` ลอง 72 คู่บน `val` (200 แถว) ได้คะแนน `val` เพิ่มขึ้น +1.6% ถึง +2.4% แต่บน `test` กลับลดลงเล็กน้อย (`91.11% → 89.63%`) แสดงให้เห็นว่า **ห้ามจูนกริดใหญ่เกินไปบน `val` ขนาดเล็ก** และต้องพิสูจน์บน `test` ที่แยกไว้เสมอ
