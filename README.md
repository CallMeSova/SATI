# SATI (สติ) — Thai SMS Scam Detection Workspace

โครงงาน **สติ (SATI): ระบบประเมินความเสี่ยงและแจ้งเตือนข้อความ SMS หลอกลวงภาษาไทยด้วยการเรียนรู้ของเครื่อง**

---

## โครงสร้างโฟลเดอร์หลัก (จัดหมวดหมู่ใหม่)

| โฟลเดอร์ | หมวดหมู่ | รายละเอียด |
|---|---|---|
| [`dataset/`](dataset/) | **ชุดข้อมูล & สคริปต์คลีนข้อมูล** | แยกต้นฉบับ `raw/`, ชุดข้อมูล `ver1/`, `ver2/`, `ver3/`, `ver4/`, สคริปต์สร้างชุดข้อมูล `scripts/` |
| [`scripts/`](scripts/) | **สคริปต์ทดลอง ML** | รัน 5-Fold CV (`run_sati_cv.py`), 3-Seed Extra (`run_sati_extra.py`), จูนบน `val` (`run_sati_tune_val.py`), เทียบ v1 (`run_sati_v1_compare.py`), สร้างรายงานมาตรฐาน (`make_report.py`) |
| [`results/`](results/) | **ผลรันการทดลอง (CSV / NPY / Report)** | แยกตามเวอร์ชัน `ver1/`–`ver4/` พร้อม `report/{report.html, report.pdf, summary.json, charts/}` template เดียวกันทุกเวอร์ชัน |
| [`reports/`](reports/) | **รายงานวิเคราะห์ (.md)** | สรุปความพร้อมข้อมูล, รายงานผล CV ver.2 / ver.3 / ver.4, เจาะลึกโค้ด 5-Fold และรายงานจูน `val` |
| [`presentations/`](presentations/) | **สไลด์นำเสนอ (PPTX / HTML / PDF)** | `01_weekly_presentation` → `02_5fold_deep_dive` → `03_ver3_vs_ver2` → `04_ver3_val_tuning` → `05_ver4_vs_ver3` |
| [`requirement/`](requirement/) | **เอกสาร Proposal & สอบ** | เล่ม Proposal (`SATI.pdf`) และถอดเสียงคอมเมนต์กรรมการ (`ถอดเสียงสอบproposal.md`) |

---

## แผนผังไฟล์สำคัญ

```text
d:\SATI\
├── dataset/
│   ├── raw/                                        # ไฟล์ต้นฉบับดิบทั้งหมด
│   │   ├── Dataset Scamer SMS.xlsx
│   │   ├── data_5_12_2026.csv
│   │   └── sms by nice - smsByNice.csv
│   ├── ver1/v1_full.csv                            # 5,192 แถว (46.4% / 53.6%)
│   ├── ver2/v2_full.csv, v2_ml.csv                 # 2,219 แถว (44.4% / 55.6%, Zero Leakage)
│   ├── ver3/v3_full.csv, v3_ml.csv                 # 2,046 แถว (50.0% / 50.0%, Zero Leakage)
│   ├── ver4/v4_new.csv, v4_full.csv, v4_balanced.csv # รวมข้อมูลใหม่ (241 / 2,415 / 2,196 แถว 50/50)
│   └── scripts/                                    # clean_and_verify_dataset.py, build_dataset_v3.py, normalize_and_merge_new_data.py, compute_kappa.py
├── scripts/
│   ├── run_sati_cv.py                              # Stratified Group 5-Fold CV + Hold-out
│   ├── run_sati_extra.py                           # 3 Seeds × 5 Folds + Calibration + Risk Bands + Top Features
│   ├── run_sati_tune_val.py                        # จูน Hyperparameter บน val (540 trials) + สอบ test ครั้งเดียว
│   ├── run_sati_v1_compare.py                      # รันเทียบชุดเก่า ver.1
│   └── make_report.py                              # สร้างรายงานมาตรฐาน template เดียว (HTML/PDF/JSON + กราฟ PNG) ใช้ได้ทุก ver
├── results/
│   ├── ver1/                                       # ผลรัน ver.1
│   ├── ver2/{cv_5fold, cv_3seeds_extra}/           # ผลรัน ver.2
│   ├── ver3/{cv_5fold, cv_3seeds_extra, val_tuned, report}/ # ผลรัน ver.3 + จูน val + รายงานมาตรฐาน
│   └── ver4/{cv_5fold, cv_5fold_full, cv_3seeds_extra, report}/ # ผลรัน ver.4 + รายงานมาตรฐาน (template เดียว)
├── reports/
│   ├── SATI_weekly_summary_dataset_readiness.md
│   ├── SATI_report_proposal_followup.md
│   ├── SATI_5fold_code_deep_dive.md
│   ├── SATI_cv_results.md                          # ผล 5-Fold ver.2
│   ├── SATI_cv_results_v3.md                       # ผล 5-Fold ver.3 (50/50)
│   ├── SATI_v3_val_tuning_report.md                # ผลจูน Hyperparameter บน val (ver.3)
│   └── SATI_cv_results_v4.md                       # ผล 5-Fold & 3-Seed ver.4
├── presentations/
│   ├── 01_weekly_presentation/SATI_weekly_slides.pptx
│   ├── 02_5fold_deep_dive/SATI_5fold_deep_dive.pptx
│   ├── 03_ver3_vs_ver2/SATI_ver3_vs_ver2.pptx
│   ├── 04_ver3_val_tuning/SATI_v3_before_after_tuning.pptx
│   └── 05_ver4_vs_ver3/SATI_v4_vs_v3_combined.{html,pdf}
└── requirement/
    ├── SATI.pdf
    └── ถอดเสียงสอบproposal.md
```

---

## คำสั่งรันสคริปต์หลัก (จาก root `d:\SATI\`)

```powershell
# 1. สร้างชุดข้อมูล ver.4 (รวมไฟล์ดิบใหม่ 2 ไฟล์ -> v4_new / v4_full / v4_balanced)
python -X utf8 .\dataset\scripts\normalize_and_merge_new_data.py

# 2. รัน Stratified Group 5-Fold CV (ver.4 50/50) และสรุปผล
.\.venv\Scripts\python.exe -X utf8 .\scripts\run_sati_cv.py --data dataset\ver4\v4_balanced.csv --out results\ver4\cv_5fold
.\.venv\Scripts\python.exe -X utf8 .\scripts\run_sati_cv.py --data dataset\ver4\v4_balanced.csv --out results\ver4\cv_5fold --aggregate

# 3. รัน 3 Seeds × 5 Folds + Calibration + Risk Bands (ver.4 50/50)
.\.venv\Scripts\python.exe -X utf8 .\scripts\run_sati_extra.py --data dataset\ver4\v4_balanced.csv --out results\ver4\cv_3seeds_extra

# 4. รันจูน Hyperparameter บน val และวัดผลครั้งสุดท้ายบน test (ver.4 50/50)
.\.venv\Scripts\python.exe -X utf8 .\scripts\run_sati_tune_val.py --data dataset\ver4\v4_balanced.csv --out results\ver4\val_tuned

# 5. สร้างรายงานมาตรฐาน (template เดียว: HTML + PDF + summary.json + กราฟ PNG ชื่อสื่อความหมาย)
#    (หรือใส่ --report ต่อท้ายคำสั่งข้อ 2/3/4 เพื่อออกรายงานอัตโนมัติหลังรันเสร็จ)
.\.venv\Scripts\python.exe -X utf8 .\scripts\make_report.py --run ver4
.\.venv\Scripts\python.exe -X utf8 .\scripts\make_report.py --run ver4 --base ver3 --all-feats  # ถ้าต้องการครบ 3 ชุดฟีเจอร์

# 6. คำนวณ Cohen's Kappa หลังผู้ติดป้ายคนที่ 2 กรอก dataset/ver3/v3_review.csv
python -X utf8 .\dataset\scripts\compute_kappa.py
```
