# SATI: ผล Stratified Group 5-Fold Cross-Validation บน `sati_dataset_ml_ready_v2.csv`

## วิธีทดสอบ (ตาม proposal หัวข้อ 1.4.2.5)
- **Stratified Group 5-Fold** แบ่งตาม `group_id` (1,407 กลุ่ม) และสมดุลตาม label
- ตรวจแล้วว่า **ไม่มีกลุ่มข้าม fold** แต่ละ fold มีข้อมูลทดสอบประมาณ 444 แถว สัดส่วน scam 55.4–55.6% ใกล้เคียงกันทุก fold
- TF-IDF ถูก fit ใหม่ในแต่ละ fold จากข้อมูลฝึกของ fold นั้นเท่านั้น (ไม่รั่ว)
- **Scam = positive class**
- เทียบ 3 ชุดฟีเจอร์ × 5 โมเดล: TF-IDF / Handcrafted 25 ตัว / รวมกัน × (Logistic Regression, Multinomial NB, Linear SVM, Random Forest, Gradient Boosting)
- รายงาน 2 แบบ: **real_only** (ประเมินเฉพาะแถวข้อมูลจริงใน fold ทดสอบ ไม่นับ augmented) เป็นตัวเลขหลัก และ **all** (รวม augmented)

> **ข้อจำกัดของการรันครั้งนี้:** เครื่องที่รันไม่มี PyThaiNLP และ XGBoost จึงใช้ char n-gram (2–4) TF-IDF แทนการตัดคำ และใช้ HistGradientBoosting แทน XGBoost ผลจึงเป็นตัวเลขอ้างอิง ให้รัน `run_sati_cv.py` บนเครื่องที่ติดตั้ง `pythainlp` และ `xgboost` เพื่อได้ตัวเลขตาม pipeline จริงของโครงงาน (สคริปต์สลับไปใช้ให้อัตโนมัติ)

## ผลหลัก (real_only, ค่าเฉลี่ย ± SD ของ 5 fold)

| ชุดฟีเจอร์ | โมเดล | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **TF-IDF** | **Linear SVM** | **95.39% ± 1.81** | 94.70% | 96.94% | **95.79% ± 1.60** |
| TF-IDF | Logistic Regression | 94.42% ± 1.98 | 94.05% | 95.80% | 94.90% ± 1.72 |
| TF-IDF + Handcrafted | Linear SVM | 94.35% ± 0.95 | 94.58% | 95.02% | 94.77% ± 0.86 |
| TF-IDF + Handcrafted | Gradient Boosting | 93.25% ± 0.81 | 93.84% | 93.76% | 93.75% ± 0.60 |
| TF-IDF + Handcrafted | Logistic Regression | 92.08% ± 1.46 | 93.19% | 92.23% | 92.63% ± 1.25 |
| Handcrafted อย่างเดียว | Gradient Boosting | 90.36% ± 0.92 | 91.19% | 91.06% | 91.05% ± 0.83 |
| Handcrafted อย่างเดียว | Logistic Regression | 87.54% ± 2.37 | 89.16% | 87.90% | 88.39% ± 2.04 |

ตารางเต็มทุกโมเดล ทั้ง real_only และ all อยู่ใน `cv_results/cv_summary.csv`

## ผล Hold-out บน test จริง 291 แถว (split ที่ให้มา)

| ชุดฟีเจอร์ | โมเดล | Accuracy | Precision | Recall | F1 | FN (scam หลุด) |
|---|---|---|---|---|---|---|
| TF-IDF | Linear SVM / LR | 94.85% | 93.29% | 97.45% | 95.33% | 4 |
| TF-IDF + Handcrafted | Linear SVM | 92.78% | 91.98% | 94.90% | 93.42% | 8 |
| TF-IDF + Handcrafted | Gradient Boosting | 93.13% | 93.63% | 93.63% | 93.63% | 10 |

## Confusion Matrix (real_only, รวมทุก fold, TF-IDF + Handcrafted, Linear SVM)

|  | ทายว่า Normal | ทายว่า Scam |
|---|---|---|
| จริงคือ Normal | 627 | 43 |
| จริงคือ Scam | 39 | 744 |

ความแม่นยำแยกตามแหล่ง (โมเดลเดียวกัน): public_github 93.3%, real_ocr 93.5%, research_curated 96.7%, augmented 96.6%

## ข้อสรุป
1. **Dataset v2 ใช้เทรน/เทสได้**: โมเดลหลักได้ 92–95% บนข้อมูลจริงด้วย Group CV ที่ไม่มี leakage SD ระหว่าง fold ราว 1–2% แสดงว่าผลค่อนข้างเสถียร
2. ตัวเลขนี้ **ต่ำกว่า 96.43% / CV F1 97.48% ในเล่มเดิม** ซึ่งเป็นเรื่องปกติหลังกำจัด leakage และข้อมูลซ้ำ ควรอัปเดตตัวเลขในเล่ม
3. ในการทดลองนี้ **TF-IDF อย่างเดียวดีที่สุด** การเพิ่ม handcrafted ทำให้ SD ต่ำลงในบางโมเดล แต่ค่าเฉลี่ยยังไม่สูงขึ้น อาจเพราะวิธีสเกลฟีเจอร์ในสคริปต์นี้ ควรทดสอบอีกครั้งด้วยการตัดคำจริง
4. Handcrafted อย่างเดียวได้ 88–90% แสดงว่าฟีเจอร์มีสัญญาณจริง ใช้ประกอบการอธิบายเหตุผลของคะแนนความเสี่ยงได้
5. จุดอ่อนที่ต้องระวัง: `public_github` และ `real_ocr` ต่ำกว่าแหล่งอื่น, 45 แถวที่ยังรอตรวจ label, และแถวซ้ำใน train ที่ยังไม่ได้ลดทอน

## วิธีรันซ้ำบนเครื่องของคุณ
```bash
pip install pandas scikit-learn pythainlp xgboost
python run_sati_cv.py --data sati_dataset_ml_ready_v2.csv --out cv_results
```
