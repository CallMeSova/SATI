# SATI Thai SMS Scam Dataset (v2.0)

ชุดข้อมูลข้อความ SMS ภาษาไทยสำหรับโครงงาน **สติ (SATI): ระบบประเมินความเสี่ยงและแจ้งเตือนข้อความ SMS หลอกลวงภาษาไทยด้วยการเรียนรู้ของเครื่อง**

---

## โครงสร้างไฟล์ในโฟลเดอร์ `dataset/`

| ไฟล์ | คำอธิบาย |
| :--- | :--- |
| `Dataset Scamer SMS.xlsx` | ไฟล์ชุดข้อมูลต้นฉบับ (Raw Workbook 6 ชีต) |
| `sati_dataset_cleaned.csv` | ชุดข้อมูล v2.0 หลังทำความสะอาด จัดกลุ่ม `group_id` แบ่ง `split` และสกัดฟีเจอร์ 25 ตัวแล้ว (**2,219 แถว, 40 คอลัมน์**, UTF-8 BOM, ปกปิด PII ทั้งใน `text` และ `text_masked`) |
| `sati_dataset_ml_ready_v2.csv` | ไฟล์สำหรับเผยแพร่และเทรนโมเดลโดยเฉพาะ (**2,219 แถว, 33 คอลัมน์** — มีเฉพาะ `text_masked`, เมทาดาต้า และ 25 Handcrafted Features `hf_01`–`hf_25` ไม่มีข้อความดิบและไม่มี PII) |
| `cleaning_changelog.csv` | บันทึกประวัติทุกแถวที่ถูกย้ายคลาส ลบออก ตัดซ้ำ หรือกันข้อมูลรั่วข้าม split (**3,411 รายการ**) |
| `review_queue.csv` | คิวตรวจซ้ำโดยผู้ติดป้ายคนที่ 2 (**257 แถว**: 40 แถวย้ายคลาส + แถวกำกวม P4 + สุ่ม stratified 15% ของข้อมูลจริง) สำหรับคำนวณ Cohen's kappa |
| `LABELING_GUIDELINE.md` | คู่มือเกณฑ์การติดป้ายกำกับและเส้นแบ่ง 5 กรณีกำกวม พร้อมตัวอย่างจริงประกอบ |
| `clean_and_verify_dataset.py` | สคริปต์ Python (Standard Library ล้วน) สำหรับสร้างชุดข้อมูล v2.0 ตรวจสอบ zero-leakage/PII และรันการทดลองเปรียบเทียบ (Ablation) |
| `compute_kappa.py` | สคริปต์คำนวณค่า Cohen's kappa ($\kappa$) และสรุปรายการเห็นต่างจาก `review_queue.csv` |
| `SATI_dataset_review_and_action_plan.md` | บันทึกผลการตรวจคุณภาพชุดข้อมูลและตารางติดตามแผนปรับปรุง 5 เฟส |

---

## การปรับปรุงสำคัญในเวอร์ชัน v2.0

1. **อุดช่องโหว่ Data Leakage ด้วย `group_id` (Near-Duplicate Clustering):**
   - จัดกลุ่มจากโครงข้อความภาษาไทย (ตัดโทเคน mask, ชื่อแบรนด์ละติน, ตัวเลข) แล้วรวมกลุ่มใกล้เคียงด้วย 4-gram Jaccard ($\ge 0.72$) ผ่าน Union-Find จาก `1,660` โครงข้อความ → รวม `253` คู่ → **`1,407` กลุ่ม** (`0` cross-class conflicts)
   - แบ่ง `val` (`217` แถว) และ `test` (`291` แถว) จาก **ข้อมูลจริงที่มีแหล่งที่มา 100%**
   - **ตัดแถว `augmented_no_source` ที่อยู่ `group_id` เดียวกับ `val`/`test` ออกทั้งหมด (`600` แถว)** และจำกัดแถวสังเคราะห์ใน `train` ไม่เกิน **`5` แถวต่อ `group_id`** (ตัดซ้ำ `2,373` แถว) เพื่อลดสัดส่วนข้อมูลสังเคราะห์จาก 72% เหลือ **34.5%** (อยู่ใน `train` เท่านั้น)
2. **กำจัด Shortcut & ปรับ Preprocessing ให้เหมือนกันทั้ง Train และ Inference:**
   - ตัด `<#>` และรหัส Android SMS Retriever Autofill 11 ตัวท้ายข้อความออกทั้งหมด (`67` แถว)
   - แก้บั๊ก `infer_category()` (`flash\s*express`) เพื่อไม่ให้โปรโมชัน `Flash Sale` ถูกจัดเป็น `delivery_alert`
3. **สกัด 25 Handcrafted Features ก่อนทำ Masking & ปิดช่องโหว่ PII:**
   - คำนวณ `hf_01_char_len` ถึง `hf_25_kw_vas_cred` จากข้อความดิบที่ผ่าน `normalize_preprocessing()` ครั้งเดียวแล้วบันทึกเป็นคอลัมน์ (`25/25` คอลัมน์มีค่าไม่เป็นศูนย์)
   - แก้ Regex การ Mask ให้จับอีเมลโดนตัดท้าย (`@gm...` → `<EMAIL>`), URL เพี้ยน/เว้นวรรคจาก OCR (`https:// `, `http:/`, `https//` → `<URL>`), LINE ID/OA Handle (`<LINE_ID>`), ชื่อบุคคล (`คุณทักษิณ`, `คุณวิชัย` → `<NAME>`), และ **คงโทเคน `3G`/`4G`/`5G` ไว้** ไม่ให้กลายเป็น `<NUMBER>G`
   - ปกปิดเบอร์โทร อีเมล LINE ID และชื่อบุคคลในคอลัมน์ `text` ด้วย (`0` เบอร์โทรดิบหลงเหลือ)

---

## สถิติชุดข้อมูล v2.0

* **จำนวนทั้งหมด:** `2,219` ข้อความ (`1,407` unique groups)
  * **`scam` (`1`):** `1,233` ข้อความ (`55.6%`)
  * **`normal` (`0`):** `986` ข้อความ (`44.4%`)
* **ข้อมูลจริงที่มีที่มา (Real Sourced):** `1,453` ข้อความ (`65.5%`) — ครบทุกแถวจาก `real_ocr`, `public_github`, `research_curated`
* **ข้อมูลสังเคราะห์หลังคัดกรอง (Augmented in Train Only):** `766` ข้อความ (`34.5%`)

### การแบ่งชุดข้อมูลแบบ Leak-Free (`split`)

| ชุดข้อมูล (`split`) | จำนวนแถว | `scam` | `normal` | `real_ocr` | `public_github` | `research_curated` | `augmented_no_source` | `group_id` ซ้อนทับชุดอื่น |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | **1,711** | 959 | 752 | 142 | 522 | 281 | 766 | **0** |
| **`val` (Real Only)** | **217** | 117 | 100 | 37 | 117 | 63 | **0** | **0** |
| **`test` (Real Only)** | **291** | 157 | 134 | 50 | 157 | 84 | **0** | **0** |
| **รวมทั้งหมด** | **2,219** | **1,233** | **986** | **229** | **796** | **428** | **766** | **0** |

> **คอลัมน์ที่ห้ามนำเข้าเป็นฟีเจอร์ X เด็ดขาด:** `id`, `text`, `label`, `label_name`, `category`, `template_id`, `group_id`, `source_type`, `source_ref`, `split`, `dataset_version`, `label_status`, `reviewer`, `evidence_ref`

---

## รายการ 25 Handcrafted Features (`hf_01`–`hf_25`)

- **กลุ่มโครงสร้างและรูปแบบข้อความ (16 ตัว):** `hf_01_char_len`, `hf_02_thai_ratio`, `hf_03_digit_count`, `hf_04_digit_ratio`, `hf_05_latin_ratio`, `hf_06_url_count`, `hf_07_has_short_url`, `hf_08_has_obfuscated_url`, `hf_09_has_phone`, `hf_10_has_line_id`, `hf_11_has_email`, `hf_12_has_otp`, `hf_13_has_account`, `hf_14_has_ussd`, `hf_15_excl_count`, `hf_16_quest_count`
- **กลุ่มคำสำคัญเชิงพฤติกรรม (9 ตัว):** `hf_17_kw_urgency`, `hf_18_kw_threat`, `hf_19_kw_action`, `hf_20_kw_money`, `hf_21_kw_reward`, `hf_22_kw_gambling`, `hf_23_kw_loan_job`, `hf_24_kw_bank_gov`, `hf_25_kw_vas_cred`

---

## ผลทดสอบ Baseline แบบ Leak-Free บนชุด Test ข้อมูลจริงล้วน (`N = 291`)

> หมายเหตุ: ตัวเลขด้านล่างรันด้วย Naive Bayes + Platt Scaling แบบ Standard Library เพื่อวัดผลโครงสร้างข้อมูลและทำ Ablation ก่อนนำเข้า Pipeline เต็ม (PyThaiNLP + 5 โมเดลหลัก)

### 1. เปรียบเทียบชุดคุณลักษณะ (Context vs Content vs Combined)
*(Train = Real + Aug weight 0.3, Calibrated on Val, Eval on 100% Real Test)*

| ชุดคุณลักษณะ | Accuracy | Precision | Recall | F1-Score | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Context Only** (`text_masked` N-grams) | 92.78% | 91.98% | 94.90% | 93.42% | 13 / 8 |
| **Content Only** (25 Handcrafted Features) | 84.19% | 86.27% | 84.08% | 85.16% | 21 / 25 |
| **Combined** (Context + Content) | 92.44% | 91.41% | 94.90% | 93.13% | 14 / 8 |

### 2. เปรียบเทียบกลยุทธ์การใช้ข้อมูลสังเคราะห์ (Ablation: Real vs Real + Aug)
*(Combined Features, Eval on 100% Real Val & Test)*

| กลยุทธ์ชุดฝึก (`train`) | Val F1 | Test Acc | Test Prec | Test Rec | Test F1 | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real Only** (`N = 945`) | 93.72% | **93.13%** | **93.63%** | 93.63% | **93.63%** | 10 / 10 |
| **Real + Aug (Capped ≤ 5, weight = 1.0)** (`N = 1,711`) | 93.67% | 92.10% | 90.85% | **94.90%** | 92.83% | 15 / 8 |
| **Real + Aug (Capped ≤ 5, weight = 0.3)** (`N = 1,711`) | **94.17%** | 92.44% | 91.41% | **94.90%** | 93.13% | 14 / 8 |

### 3. การกระจายความเสี่ยง 3 ระดับหลังทำ Platt Scaling (บน Real Test `N = 291`)

| ระดับความเสี่ยง | จำนวนข้อความ | Scam จริง | Normal จริง | อัตรา Scam จริงในกลุ่ม |
| :--- | :---: | :---: | :---: | :---: |
| **สีเขียว (0–39%)** | 120 | 5 | 115 | **4.2%** |
| **สีเหลือง (40–79%)** | 29 | 14 | 15 | **48.3%** |
| **สีแดง (80–100%)** | 142 | 138 | 4 | **97.2%** |

---

## วิธีรันสคริปต์สร้างชุดข้อมูลและคำนวณ Kappa

```powershell
# สร้างไฟล์ v2.0 + ตรวจสอบ leakage/PII + รัน Ablation
python -X utf8 .\dataset\clean_and_verify_dataset.py

# คำนวณ Cohen's kappa หลังผู้ติดป้ายคนที่ 2 กรอก review_queue.csv
python -X utf8 .\dataset\compute_kappa.py
```
