# SATI (สติ) — Thai SMS Scam Detection Workspace

โครงงาน **สติ (SATI): ระบบประเมินความเสี่ยงและแจ้งเตือนข้อความ SMS หลอกลวงภาษาไทยด้วยการเรียนรู้ของเครื่อง**

---

## โครงสร้างโฟลเดอร์หลัก (จัดหมวดหมู่ใหม่)

| โฟลเดอร์ | หมวดหมู่ | รายละเอียด |
|---|---|---|
| [`dataset/`](dataset/) | **ชุดข้อมูล & สคริปต์คลีนข้อมูล** | แยกต้นฉบับ `raw/`, ชุดข้อมูล `ver1/`, `ver2/`, `ver3/`, สคริปต์สร้างชุดข้อมูล `scripts/`, และคู่มือติดป้าย `docs/` |
| [`scripts/`](scripts/) | **สคริปต์ทดลอง ML** | รัน 5-Fold CV (`run_sati_cv.py`), 3-Seed Extra (`run_sati_extra.py`), จูนบน `val` (`run_sati_tune_val.py`), เทียบ v1 (`run_sati_v1_compare.py`) |
| [`results/`](results/) | **ผลรันการทดลอง (CSV / NPY)** | แยกตามเวอร์ชัน `ver1/`, `ver2/` (`cv_5fold`, `cv_3seeds_extra`), และ `ver3/` (`cv_5fold`, `cv_3seeds_extra`, `val_tuned`) |
| [`reports/`](reports/) | **รายงานวิเคราะห์ (.md)** | สรุปความพร้อมข้อมูล, รายงานผล CV ver.2 / ver.3, เจาะลึกโค้ด 5-Fold และรายงานจูน `val` |
| [`presentations/`](presentations/) | **สไลด์นำเสนอ (PPTX / PDF / PNG)** | เรียงตามลำดับ `01_weekly_presentation` → `02_5fold_deep_dive` → `03_ver3_vs_ver2` → `04_ver3_val_tuning` |
| [`requirement/`](requirement/) | **เอกสาร Proposal & สอบ** | เล่ม Proposal (`SATI.pdf`) และถอดเสียงคอมเมนต์กรรมการ (`ถอดเสียงสอบproposal.md`) |

---

## แผนผังไฟล์สำคัญ

```text
d:\SATI\
├── dataset/
│   ├── raw/Dataset Scamer SMS.xlsx                 # ไฟล์ต้นฉบับดิบ
│   ├── ver1/sati_dataset_v1.csv                    # 5,192 แถว (46.4% / 53.6%)
│   ├── ver2/sati_dataset_ml_ready_v2.csv           # 2,219 แถว (44.4% / 55.6%, Zero Leakage)
│   ├── ver3/sati_dataset_ml_ready_v3.csv           # 2,046 แถว (50.0% / 50.0%, Zero Leakage)
│   ├── scripts/                                    # clean_and_verify_dataset.py, build_dataset_v3.py, compute_kappa.py
│   └── docs/                                       # README.md, LABELING_GUIDELINE.md, review & action plan
├── scripts/
│   ├── run_sati_cv.py                              # Stratified Group 5-Fold CV + Hold-out
│   ├── run_sati_extra.py                           # 3 Seeds × 5 Folds + Calibration + Risk Bands + Top Features
│   ├── run_sati_tune_val.py                        # จูน Hyperparameter บน val (540 trials) + สอบ test ครั้งเดียว
│   └── run_sati_v1_compare.py                      # รันเทียบชุดเก่า ver.1
├── results/
│   ├── ver1/                                       # ผลรัน ver.1
│   ├── ver2/{cv_5fold, cv_3seeds_extra}/           # ผลรัน ver.2
│   └── ver3/{cv_5fold, cv_3seeds_extra, val_tuned}/# ผลรัน ver.3 + ผลจูนบน val
├── reports/
│   ├── SATI_weekly_summary_dataset_readiness.md
│   ├── SATI_report_proposal_followup.md
│   ├── SATI_5fold_code_deep_dive.md
│   ├── SATI_cv_results.md                          # ผล 5-Fold ver.2
│   ├── SATI_cv_results_v3.md                       # ผล 5-Fold ver.3 (50/50)
│   └── SATI_v3_val_tuning_report.md                # ผลจูน Hyperparameter บน val (ver.3)
├── presentations/
│   ├── 01_weekly_presentation/SATI_weekly_slides.pptx
│   ├── 02_5fold_deep_dive/SATI_5fold_deep_dive.pptx
│   ├── 03_ver3_vs_ver2/SATI_ver3_vs_ver2.pptx
│   └── 04_ver3_val_tuning/SATI_v3_before_after_tuning.pptx
└── requirement/
    ├── SATI.pdf
    └── ถอดเสียงสอบproposal.md
```

---

## คำสั่งรันสคริปต์หลัก (จาก root `d:\SATI\`)

```powershell
# 1. สร้างชุดข้อมูล ver.3 (50/50)
python -X utf8 .\dataset\scripts\build_dataset_v3.py

# 2. รัน Stratified Group 5-Fold CV (ver.3) และสรุปผล
python -X utf8 .\scripts\run_sati_cv.py --data dataset\ver3\sati_dataset_ml_ready_v3.csv --out results\ver3\cv_5fold
python -X utf8 .\scripts\run_sati_cv.py --data dataset\ver3\sati_dataset_ml_ready_v3.csv --out results\ver3\cv_5fold --aggregate

# 3. รัน 3 Seeds × 5 Folds + Calibration + Risk Bands (ver.3)
python -X utf8 .\scripts\run_sati_extra.py --data dataset\ver3\sati_dataset_ml_ready_v3.csv --out results\ver3\cv_3seeds_extra

# 4. รันจูน Hyperparameter บน val และวัดผลครั้งสุดท้ายบน test (ver.3)
python -X utf8 .\scripts\run_sati_tune_val.py --data dataset\ver3\sati_dataset_ml_ready_v3.csv --out results\ver3\val_tuned

# 5. คำนวณ Cohen's Kappa หลังผู้ติดป้ายคนที่ 2 กรอก dataset/ver3/review_queue_v3.csv
python -X utf8 .\dataset\scripts\compute_kappa.py
```
