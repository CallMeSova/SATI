"""
SATI Thai SMS Dataset Normalization, Normal/Scam Separation & Merge Pipeline (v4.0)

Processes the 2 new raw SMS files:
  1. dataset/raw/data_5_12_2026.csv          (OCR screenshots: real_ocr)
  2. dataset/raw/sms by nice - smsByNice.csv (Android SMS Exporter: real_sms_export)

Performs:
  1. Artifact cleaning & SATI shared normalization (HTML entities, MMS image tags,
     zero-width/NBSP/stray control chars, markdown bold/escaped USSD `\\*`/`\\#`,
     OCR typo `ฃค`->`ขค`, `<#>` & autofill hash stripping).
  2. Noise/non-SMS filtering (OCR UI fragments, `#ERROR!`, non-SMS AI chat MMS,
     English-only rows).
  3. Labeling into Normal (0) vs Scam (1) following `LABELING_GUIDELINE.md`
     (Paid VAS horoscope/lucky-draw traps `*236#`, `*168#`, `*451#`, and paid VAS
     trial welcome trap -> Scam = 1; official AIS/dtac/True/OTP/bus booking/*137
     cancel notices -> Normal = 0).
  4. Full SATI v2/v3 schema generation: 25 handcrafted features (`hf_01`..`hf_25`)
     computed BEFORE PII masking, privacy-safe `text`, `text_masked`, `template_id`,
     `group_id` (Thai-skeleton + 4-gram Jaccard Union-Find >= 0.72), `category`.
  5. Writes ONLY 3 clean output files into `dataset/ver4/` (keeping ver1–ver3 intact):
     - v4_new.csv      (the 2 new files normalized & merged)
     - v4_full.csv     (existing dataset + 2 new files merged, all rows)
     - v4_balanced.csv (existing + 2 new files balanced 50/50, zero leakage)

Pure Python Standard Library (zero external dependencies), deterministic `RANDOM_SEED = 42`.
"""

import csv
import html
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import build_dataset_v3 as v3
import clean_and_verify_dataset as v2

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw"
VER4_DIR = BASE_DIR / "ver4"

VER4_DIR.mkdir(exist_ok=True, parents=True)

XLSX_PATH = RAW_DIR / "Dataset Scamer SMS.xlsx"
DATA_5_12_PATH = RAW_DIR / "data_5_12_2026.csv"
SMS_BY_NICE_PATH = RAW_DIR / "sms by nice - smsByNice.csv"

DATASET_VERSION = "v4.0"
MAX_AUG_PER_GROUP = v2.MAX_AUG_PER_GROUP
RANDOM_SEED = v2.RANDOM_SEED

SOURCE_PRIORITY_V4 = {
    'real_sms_export': 1,
    'real_ocr': 2,
    'public_github': 3,
    'research_curated': 4,
    'augmented_no_source': 5,
}

# Explicit audit DROP decisions for `data_5_12_2026.csv` (1-based row indices)
D5_DROP_REASONS = {
    4: 'ocr_banner_duplicate_fragment',
    5: 'ocr_ui_status_bar',
    6: 'ocr_ui_banner_fragment',
    7: 'ocr_garbled_ui',
    8: 'ocr_garbled_ui',
    9: 'ocr_banner_footnote_fragment',
    10: 'ocr_date_fragment',
    12: 'merged_into_row11_ais_id_mms',
    13: 'merged_into_row11_ais_id_mms',
    14: 'merged_into_row11_ais_id_mms',
    15: 'merged_into_row11_ais_id_mms',
    16: 'ocr_chat_timestamp',
    18: 'spreadsheet_error_placeholder',
    28: 'spreadsheet_error_placeholder',
    46: 'ocr_truncated_fragment',
    50: 'ocr_truncated_fragment',
    58: 'ocr_truncated_fragment',
    59: 'ocr_truncated_fragment',
    64: 'ocr_truncated_fragment',
    68: 'ocr_truncated_fragment',
    69: 'ocr_truncated_fragment',
    74: 'ocr_garbled_duplicate',
    78: 'ocr_truncated_fragment',
    83: 'spreadsheet_error_placeholder',
    87: 'ocr_truncated_fragment',
    92: 'ocr_truncated_fragment',
    100: 'ocr_garbled_fragment',
    101: 'ocr_garbled_duplicate',
}

# Explicit SCAM (label=1) rows in `data_5_12_2026.csv` per LABELING_GUIDELINE.md
# (Paid VAS horoscope / lucky-draw traps `*236#`, `*168#`, `*451#` and paid VAS trial trap)
D5_SCAM_ROWS = {1, 2, 3, 53, 54, 55, 56, 57, 106, 110, 111}

CLEAN_FIELDNAMES = [
    'id', 'text', 'text_masked', 'label', 'label_name', 'category',
    'template_id', 'source_type', 'source_ref',
    'group_id', 'split', 'dataset_version', 'label_status', 'reviewer', 'evidence_ref',
] + v2.HANDCRAFTED_COLS

ML_FIELDNAMES = [
    'id', 'text_masked', 'label', 'group_id', 'split', 'source_type',
    'label_status', 'dataset_version',
] + v2.HANDCRAFTED_COLS


def clean_new_raw_artifacts(text):
    """Normalize OCR/export artifacts before applying SATI shared preprocessing."""
    t = str(text)
    t = html.unescape(t)
    # Remove MMS image attachment placeholders like `[image/png]`, `[image/jpeg]`
    t = re.sub(r'\[image/[a-zA-Z0-9.+-]+\]', ' ', t)
    # Remove zero-width / stray control / NBSP characters
    t = t.replace('\u200b', '').replace('\u0e00', '').replace('\ufeff', '').replace('\xa0', ' ')
    # Unescape markdown/OCR backslash escapes in USSD codes
    t = t.replace(r'\*', '*').replace(r'\#', '#')
    # Fix double-escaped USSD prefix like **777*34# -> *777*34#
    t = re.sub(r'\*\*(\d{3,4}\*\d+#)', r'*\1', t)
    # Strip markdown bold wrappers **...** -> ...
    t = re.sub(r'\*\*([^*]+)\*\*', r'\1', t)
    # Strip stray trailing asterisk after USSD code (*103#* -> *103#)
    t = re.sub(r'(\*\d[\d*]*#)\*', r'\1', t)
    # Fix Thai OCR typo `ฃค` -> `ขค`
    t = t.replace('ฃค', 'ขค')
    # Fix OCR space inside `t mn.app.link` -> `tmn.app.link`
    t = re.sub(r'\bt\s+mn\.app\.link', 'tmn.app.link', t, flags=re.I)
    # Standard SATI shared preprocessing
    return v2.normalize_preprocessing(t)


def build_record(sheet, rnum, raw_norm, label, src_type, src_ref, evidence_ref,
                 dataset_version, label_status, reviewer, was_relabeled=False):
    hf_feats = v2.extract_handcrafted_25(raw_norm)
    safe_text = v2.sanitize_text_pii(raw_norm)
    masked = v2.mask_text_v2(raw_norm)
    tmpl_id, _ = v2.make_template_id(masked)

    rec = {
        'sheet': sheet,
        'row': rnum,
        'text': safe_text,
        'text_masked': masked,
        'label': label,
        'label_name': 'scam' if label == 1 else 'normal',
        'category': v2.infer_category(raw_norm, label),
        'template_id': tmpl_id,
        'source_type': src_type,
        'source_ref': src_ref,
        'dataset_version': dataset_version,
        'label_status': label_status,
        'reviewer': reviewer,
        'evidence_ref': evidence_ref,
        'priority': SOURCE_PRIORITY_V4[src_type],
        '_raw_dedup_key': raw_norm.lower(),
        '_was_relabeled': was_relabeled,
    }
    rec.update(hf_feats)
    return rec


def load_new_batch_candidates(dataset_version="new_2026_12_05"):
    """Load, clean, filter, and label rows from the 2 new CSV files."""
    candidates = []
    changelog = []
    stats = Counter()

    # 1. data_5_12_2026.csv (no header row: col0=text, col1=image_filename)
    with open(DATA_5_12_PATH, encoding='utf-8-sig', newline='') as f:
        d5_rows = list(csv.reader(f))

    for rnum, row in enumerate(d5_rows, start=1):
        raw_text = str(row[0]).strip() if row else ''
        img_name = str(row[1]).strip() if len(row) > 1 else ''
        stats['raw_data_5_12_2026'] += 1

        if not raw_text:
            stats['dropped_empty'] += 1
            continue

        if rnum in D5_DROP_REASONS:
            reason = D5_DROP_REASONS[rnum]
            stats[f'dropped_{reason}'] += 1
            changelog.append({
                'sheet': 'data_5_12_2026', 'row': rnum, 'orig_label': '', 'new_label': '',
                'action': 'DROP', 'reason': reason, 'text': v2.sanitize_text_pii(clean_new_raw_artifacts(raw_text))
            })
            continue

        # Combine multi-line OCR split of AIS ID MMS (rows 11..15)
        if rnum == 11:
            combined_raw = ' '.join(d5_rows[k - 1][0].strip() for k in (11, 12, 13, 14, 15))
            raw_norm = clean_new_raw_artifacts(combined_raw)
            changelog.append({
                'sheet': 'data_5_12_2026', 'row': rnum, 'orig_label': '', 'new_label': 0,
                'action': 'MERGE', 'reason': 'merged_multiline_ocr_rows_11_to_15',
                'text': v2.sanitize_text_pii(raw_norm)
            })
        else:
            raw_norm = clean_new_raw_artifacts(raw_text)

        th_cnt = len(v2.THAI_RE.findall(raw_norm))
        en_cnt = len(v2.ENG_RE.findall(raw_norm))
        th_ratio = th_cnt / max(th_cnt + en_cnt, 1)
        if th_cnt == 0 or (en_cnt >= 40 and th_ratio < 0.25):
            stats['dropped_non_thai'] += 1
            reason = 'non_thai_english_only' if th_cnt == 0 else 'english_dominant_sentence'
            changelog.append({
                'sheet': 'data_5_12_2026', 'row': rnum, 'orig_label': '', 'new_label': '',
                'action': 'DROP', 'reason': reason, 'text': v2.sanitize_text_pii(raw_norm)
            })
            continue

        label = 1 if rnum in D5_SCAM_ROWS else 0
        was_flagged = (rnum == 106)  # VAS trial notice flagged for 2nd review confirmation
        label_status = 'needs_second_review' if was_flagged else 'auto_sourced'
        reviewer = 'audit_v4_pending_2nd' if was_flagged else 'guideline_v2_audited'
        src_ref = f"data_5_12_2026:row{rnum}|{img_name}"
        evidence_ref = f"ocr_image:{img_name}"

        rec = build_record(
            sheet='data_5_12_2026', rnum=rnum, raw_norm=raw_norm, label=label,
            src_type='real_ocr', src_ref=src_ref, evidence_ref=evidence_ref,
            dataset_version=dataset_version, label_status=label_status,
            reviewer=reviewer, was_relabeled=False
        )
        candidates.append(rec)

    # 2. sms by nice - smsByNice.csv (rows 1-4 are export banner, blanks, header)
    with open(SMS_BY_NICE_PATH, encoding='utf-8-sig', newline='') as f:
        sn_rows = list(csv.reader(f))

    for rnum, row in enumerate(sn_rows[4:], start=5):
        dt, dirc, cont, ph, txt, typ = (row + [''] * 6)[:6]
        stats['raw_smsByNice'] += 1
        raw_text = str(txt).strip()
        if not raw_text:
            stats['dropped_empty'] += 1
            continue

        # Drop non-SMS AI assistant chat log (+18339913448)
        if cont.strip() != 'AIS' or dirc.strip() == 'Sent':
            stats['dropped_non_sms_chat'] += 1
            changelog.append({
                'sheet': 'smsByNice', 'row': rnum, 'orig_label': '', 'new_label': '',
                'action': 'DROP', 'reason': f'non_sms_chat_{dirc}_{cont}',
                'text': v2.sanitize_text_pii(clean_new_raw_artifacts(raw_text))
            })
            continue

        raw_norm = clean_new_raw_artifacts(raw_text)
        th_cnt = len(v2.THAI_RE.findall(raw_norm))
        en_cnt = len(v2.ENG_RE.findall(raw_norm))
        th_ratio = th_cnt / max(th_cnt + en_cnt, 1)
        if th_cnt == 0 or (en_cnt >= 40 and th_ratio < 0.25):
            stats['dropped_non_thai'] += 1
            reason = 'non_thai_english_only' if th_cnt == 0 else 'english_dominant_sentence'
            changelog.append({
                'sheet': 'smsByNice', 'row': rnum, 'orig_label': '', 'new_label': '',
                'action': 'DROP', 'reason': reason, 'text': v2.sanitize_text_pii(raw_norm)
            })
            continue

        src_ref = f"smsByNice:row{rnum}|{cont}|{dt}"
        evidence_ref = f"sms_exporter:smsByNice:{dt}"
        rec = build_record(
            sheet='smsByNice', rnum=rnum, raw_norm=raw_norm, label=0,
            src_type='real_sms_export', src_ref=src_ref, evidence_ref=evidence_ref,
            dataset_version=dataset_version, label_status='auto_sourced',
            reviewer='sender_verified_AIS', was_relabeled=False
        )
        candidates.append(rec)

    return candidates, changelog, stats


def load_existing_xlsx_candidates(dataset_version="v4.0"):
    """Load existing Dataset Scamer SMS.xlsx with exact v2/v3 audit rules."""
    sheets = v2.read_xlsx(XLSX_PATH)
    candidates = []
    changelog = []
    stats = Counter()

    sheet_specs = [
        ('Scam', 1),
        ('Real', 0),
        ('research Fake', 1),
        ('research Real', 0),
    ]

    for sname, orig_label in sheet_specs:
        for rnum, arr in sheets[sname]:
            raw_text = str(arr[0]).strip()
            if not raw_text:
                stats['dropped_empty'] += 1
                continue
            src_type, src_ref, evidence_ref = v2.get_source_info(sname, rnum, arr)
            stats[f'raw_{sname}'] += 1

            if (sname == 'Scam' and rnum in v2.SCAM_DROP) or \
               (sname == 'Real' and rnum in v2.REAL_DROP) or \
               (sname == 'research Fake' and rnum in v2.RFAKE_DROP):
                stats['dropped_garbage_or_placeholder'] += 1
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': '',
                    'action': 'DROP', 'reason': 'garbage_ocr_nonsms_or_placeholder',
                    'text': v2.sanitize_text_pii(raw_text)
                })
                continue

            th_cnt = len(v2.THAI_RE.findall(raw_text))
            en_cnt = len(v2.ENG_RE.findall(raw_text))
            th_ratio = th_cnt / max(th_cnt + en_cnt, 1)
            if th_cnt == 0 or (en_cnt >= 40 and th_ratio < 0.25):
                stats['dropped_non_thai'] += 1
                reason = 'non_thai_english_only' if th_cnt == 0 else 'english_dominant_sentence'
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': '',
                    'action': 'DROP', 'reason': reason, 'text': v2.sanitize_text_pii(raw_text)
                })
                continue

            new_label = orig_label
            was_relabeled = False
            if sname == 'Scam' and rnum in v2.SCAM_TO_NORMAL:
                new_label = 0
                was_relabeled = True
                stats['moved_scam_to_normal'] += 1
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': new_label,
                    'action': 'RELABEL', 'reason': 'confirmed_official_legit_sms',
                    'text': v2.sanitize_text_pii(raw_text)
                })
            elif sname == 'Real' and rnum in v2.REAL_TO_SCAM:
                new_label = 1
                was_relabeled = True
                reason = 'vas_paid_horoscope_trap' if rnum in (635, 1230, 2243) else 'confirmed_gambling_scam'
                stats['moved_real_to_scam'] += 1
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': new_label,
                    'action': 'RELABEL', 'reason': reason, 'text': v2.sanitize_text_pii(raw_text)
                })

            raw_norm = v2.normalize_preprocessing(raw_text)
            if src_ref in v2.FLAGGED_AMBIGUOUS_REFS or was_relabeled:
                label_status = 'needs_second_review'
                reviewer = 'audit_v1_pending_2nd'
            elif src_type == 'augmented_no_source':
                label_status = 'auto_augmented'
                reviewer = 'none_synthetic'
            else:
                label_status = 'auto_sourced'
                reviewer = 'source_original'

            rec = build_record(
                sheet=sname, rnum=rnum, raw_norm=raw_norm, label=new_label,
                src_type=src_type, src_ref=src_ref, evidence_ref=evidence_ref,
                dataset_version=dataset_version, label_status=label_status,
                reviewer=reviewer, was_relabeled=was_relabeled
            )
            candidates.append(rec)

    return candidates, changelog, stats


def deduplicate_exact(candidates, changelog, stats):
    candidates.sort(key=lambda x: (x['priority'], x['sheet'], x['row']))
    seen_exact = {}
    deduped = []
    for rec in candidates:
        key = rec['_raw_dedup_key']
        if key in seen_exact:
            prev = seen_exact[key]
            stats['dropped_exact_duplicate'] += 1
            reason = 'exact_duplicate_same_class' if prev['label'] == rec['label'] else 'exact_duplicate_CONFLICT'
            changelog.append({
                'sheet': rec['sheet'], 'row': rec['row'], 'orig_label': rec['label'], 'new_label': '',
                'action': 'DROP', 'reason': reason, 'text': rec['text']
            })
            continue
        seen_exact[key] = rec
        deduped.append(rec)
    return deduped


def write_csv(path, rows, fieldnames):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})


def run_hygiene_assertions(rows, label="dataset"):
    phones_in_text = sum(1 for r in rows if v2.PHONE_RE.search(r['text']))
    hash_angle_rem = sum(1 for r in rows if '<#>' in r['text'] or '<#>' in r['text_masked'])
    digits_in_masked = sum(1 for r in rows if re.search(r'\d', re.sub(r'[345]G', '', r['text_masked'])))
    urls_in_masked = sum(1 for r in rows if re.search(r'https?[:/]|www\.', r['text_masked'], re.I))
    assert phones_in_text == 0, f"[{label}] raw phones remaining: {phones_in_text}"
    assert hash_angle_rem == 0, f"[{label}] <#> remaining: {hash_angle_rem}"
    assert digits_in_masked == 0, f"[{label}] digits in text_masked: {digits_in_masked}"
    assert urls_in_masked == 0, f"[{label}] urls in text_masked: {urls_in_masked}"


def build_new_batch_outputs():
    """Part A: Normalize, separate normal/scam labels, and merge the 2 new files -> v4_new.csv."""
    candidates, changelog, stats = load_new_batch_candidates(dataset_version=DATASET_VERSION)
    deduped = deduplicate_exact(candidates, changelog, stats)
    n_uniq_sk, n_merges, n_groups = v2.build_group_ids(deduped, jaccard_thresh=0.72, min_len=18)

    grp_labels = defaultdict(set)
    for r in deduped:
        grp_labels[r['group_id']].add(r['label'])
    conflicts = [g for g, ls in grp_labels.items() if len(ls) > 1]
    assert len(conflicts) == 0, f"Cross-class group conflicts in new batch: {conflicts}"

    deduped.sort(key=lambda x: (x['label'], x['priority'], x['sheet'], x['row']))
    for idx, rec in enumerate(deduped, start=1):
        rec['id'] = f"NEW_{idx:05d}"
        rec['split'] = 'unassigned'

    normal_rows = [r for r in deduped if r['label'] == 0]
    scam_rows = [r for r in deduped if r['label'] == 1]

    write_csv(VER4_DIR / "v4_new.csv", deduped, CLEAN_FIELDNAMES)
    run_hygiene_assertions(deduped, label="v4_new")

    print("=" * 78)
    print("1) NEW BATCH MERGED (data_5_12_2026 + smsByNice)")
    print("=" * 78)
    print(f"  File  : {VER4_DIR / 'v4_new.csv'}")
    print(f"  Total : {len(deduped)} | Normal={len(normal_rows)} | Scam={len(scam_rows)} | Groups={n_groups}")
    print(f"  Source: {dict(Counter((r['sheet'], r['label_name']) for r in deduped))}")


def build_ver4_merged_outputs():
    """Part B: Merge the 2 new normalized files with existing SATI dataset -> dataset/ver4/."""
    old_cands, old_log, old_stats = load_existing_xlsx_candidates(dataset_version=DATASET_VERSION)
    new_cands, new_log, new_stats = load_new_batch_candidates(dataset_version=DATASET_VERSION)

    candidates = old_cands + new_cands
    changelog = old_log + new_log
    stats = old_stats + new_stats

    deduped = deduplicate_exact(candidates, changelog, stats)
    n_uniq_sk, n_merges, n_groups = v2.build_group_ids(deduped, jaccard_thresh=0.72, min_len=18)

    grp_labels = defaultdict(set)
    for r in deduped:
        grp_labels[r['group_id']].add(r['label'])
    conflicts = [g for g, ls in grp_labels.items() if len(ls) > 1]
    assert len(conflicts) == 0, f"Cross-class group conflicts in v4 merged: {conflicts}"

    # Group aggregation
    grp_to_recs = defaultdict(list)
    for r in deduped:
        grp_to_recs[r['group_id']].append(r)

    real_groups_by_label = {0: [], 1: []}
    for gid, grecs in sorted(grp_to_recs.items()):
        real_in_g = [r for r in grecs if r['source_type'] != 'augmented_no_source']
        if real_in_g:
            top_real = sorted(real_in_g, key=lambda x: x['priority'])[0]
            primary_cat = Counter(r['category'] for r in real_in_g).most_common(1)[0][0]
            real_groups_by_label[top_real['label']].append({
                'gid': gid,
                'label': top_real['label'],
                'source_type': top_real['source_type'],
                'n_real': len(real_in_g),
                'n_rows': len(real_in_g),
                'category': primary_cat,
            })

    # --- 1) Full merged leak-free split (keeps ALL real rows + leak-free capped augmented) ---
    rng_full = random.Random(RANDOM_SEED)
    full_test_gids, full_val_gids, full_train_real_gids = set(), set(), set()
    for lab in (0, 1):
        tot_lab = sum(g['n_real'] for g in real_groups_by_label[lab])
        t_test = int(round(tot_lab * 0.20))
        t_val = int(round(tot_lab * 0.15))
        tg, vg, trg = v3.split_real_groups_exact(real_groups_by_label[lab], t_test, t_val, rng_full)
        full_test_gids |= tg
        full_val_gids |= vg
        full_train_real_gids |= trg

    full_rows = []
    aug_kept_full = Counter()
    deduped.sort(key=lambda x: (x['priority'], x['sheet'], x['row']))
    for rec in deduped:
        rec_copy = dict(rec)
        gid = rec_copy['group_id']
        is_aug = (rec_copy['source_type'] == 'augmented_no_source')
        if is_aug:
            if gid in full_val_gids or gid in full_test_gids:
                continue
            if aug_kept_full[gid] >= MAX_AUG_PER_GROUP:
                continue
            aug_kept_full[gid] += 1
            rec_copy['split'] = 'train'
        else:
            if gid in full_test_gids:
                rec_copy['split'] = 'test'
            elif gid in full_val_gids:
                rec_copy['split'] = 'val'
            else:
                rec_copy['split'] = 'train'
        full_rows.append(rec_copy)

    full_rows.sort(key=lambda x: (x['label'], x['priority'], x['sheet'], x['row']))
    for idx, rec in enumerate(full_rows, start=1):
        rec['id'] = f"SMS_{idx:05d}"

    write_csv(VER4_DIR / "v4_full.csv", full_rows, CLEAN_FIELDNAMES)
    run_hygiene_assertions(full_rows, label="v4_full")

    # --- 2) Exact 50/50 Balanced v4 (matching v3 design, preserving 100% of minority real class!) ---
    n_real_0 = sum(g['n_real'] for g in real_groups_by_label[0])
    n_real_1 = sum(g['n_real'] for g in real_groups_by_label[1])
    target_real_per_class = min(n_real_0, n_real_1)

    rng = random.Random(RANDOM_SEED)
    dropped_real_gids = set()

    if n_real_0 != n_real_1:
        majority_lab = 0 if n_real_0 > n_real_1 else 1
        minority_lab = 1 - majority_lab
        excess_real = abs(n_real_0 - n_real_1)

        src_maj = Counter()
        src_min = Counter()
        for g in real_groups_by_label[majority_lab]:
            src_maj[g['source_type']] += g['n_real']
        for g in real_groups_by_label[minority_lab]:
            src_min[g['source_type']] += g['n_real']

        # Drop surplus proportionally from sources where majority exceeds minority
        surplus_sources = sorted(s for s in src_maj if src_maj[s] > src_min[s])
        raw_surplus = {s: src_maj[s] - src_min[s] for s in surplus_sources}
        tot_surplus = sum(raw_surplus.values())

        rem_excess = excess_real
        for idx_s, s in enumerate(surplus_sources):
            if idx_s == len(surplus_sources) - 1:
                drop_s = rem_excess
            else:
                drop_s = min(rem_excess, int(round(excess_real * raw_surplus[s] / tot_surplus)))
            pool_s = [g for g in real_groups_by_label[majority_lab] if g['source_type'] == s]
            # Make sure we don't ask to drop more than pool allows
            max_pool = sum(g['n_real'] for g in pool_s)
            drop_s = min(drop_s, max_pool)
            dropped_real_gids |= v3.select_groups_to_drop_exact(pool_s, drop_s, rng)
            rem_excess -= drop_s

    kept_real_0 = [g for g in real_groups_by_label[0] if g['gid'] not in dropped_real_gids]
    kept_real_1 = [g for g in real_groups_by_label[1] if g['gid'] not in dropped_real_gids]
    assert sum(g['n_real'] for g in kept_real_0) == target_real_per_class
    assert sum(g['n_real'] for g in kept_real_1) == target_real_per_class

    target_test_per_class = int(round(target_real_per_class * 0.20))
    target_val_per_class = int(round(target_real_per_class * 0.15))

    test_gids_0, val_gids_0, train_gids_0 = v3.split_real_groups_exact(
        kept_real_0, target_test_per_class, target_val_per_class, rng
    )
    test_gids_1, val_gids_1, train_gids_1 = v3.split_real_groups_exact(
        kept_real_1, target_test_per_class, target_val_per_class, rng
    )

    test_gids = test_gids_0 | test_gids_1
    val_gids = val_gids_0 | val_gids_1
    train_real_gids = train_gids_0 | train_gids_1

    real_final = []
    aug_candidates_by_label = {0: [], 1: []}
    aug_kept_per_grp = Counter()

    for rec in deduped:
        gid = rec['group_id']
        is_aug = (rec['source_type'] == 'augmented_no_source')
        if gid in dropped_real_gids:
            stats['dropped_v4_balance_real_group'] += 1
            changelog.append({
                'sheet': rec['sheet'], 'row': rec['row'], 'orig_label': rec['label'], 'new_label': '',
                'action': 'DROP', 'reason': 'v4_balance_50_50_real_group_drop', 'text': rec['text']
            })
            continue
        if is_aug:
            if gid in val_gids or gid in test_gids:
                stats['dropped_aug_leaks_val_or_test'] += 1
                changelog.append({
                    'sheet': rec['sheet'], 'row': rec['row'], 'orig_label': rec['label'], 'new_label': '',
                    'action': 'DROP', 'reason': 'augmented_leaks_val_or_test_group', 'text': rec['text']
                })
                continue
            if aug_kept_per_grp[gid] >= MAX_AUG_PER_GROUP:
                stats['dropped_aug_group_cap'] += 1
                changelog.append({
                    'sheet': rec['sheet'], 'row': rec['row'], 'orig_label': rec['label'], 'new_label': '',
                    'action': 'DROP', 'reason': f'augmented_group_cap_gt_{MAX_AUG_PER_GROUP}', 'text': rec['text']
                })
                continue
            aug_kept_per_grp[gid] += 1
            rec['split'] = 'train'
            aug_candidates_by_label[rec['label']].append(rec)
        else:
            if gid in test_gids:
                rec['split'] = 'test'
            elif gid in val_gids:
                rec['split'] = 'val'
            else:
                rec['split'] = 'train'
            real_final.append(rec)

    # Exact 50/50 balancing on augmented rows
    target_aug_per_class = min(len(aug_candidates_by_label[0]), len(aug_candidates_by_label[1]))
    aug_final = []
    for lab in (0, 1):
        recs = aug_candidates_by_label[lab]
        excess = len(recs) - target_aug_per_class
        if excess == 0:
            aug_final.extend(recs)
            continue

        by_gid = defaultdict(list)
        for r in recs:
            by_gid[r['group_id']].append(r)

        aug_only_grps = []
        for gid, grecs in sorted(by_gid.items()):
            if gid not in train_real_gids:
                primary_cat = Counter(r['category'] for r in grecs).most_common(1)[0][0]
                aug_only_grps.append({'gid': gid, 'n_rows': len(grecs), 'category': primary_cat})

        by_cat = defaultdict(list)
        for g in aug_only_grps:
            by_cat[g['category']].append(g)
        for cat in by_cat:
            rng.shuffle(by_cat[cat])
        cats = sorted(by_cat.keys())
        rng.shuffle(cats)

        dropped_aug_gids = set()
        dropped_aug_rows = 0
        made_progress = True
        while dropped_aug_rows < excess and made_progress:
            made_progress = False
            for cat in cats:
                if dropped_aug_rows >= excess:
                    break
                rem = excess - dropped_aug_rows
                pool = by_cat[cat]
                pick_idx = None
                for i, g in enumerate(pool):
                    if g['n_rows'] <= rem:
                        pick_idx = i
                        break
                if pick_idx is not None:
                    g = pool.pop(pick_idx)
                    dropped_aug_gids.add(g['gid'])
                    dropped_aug_rows += g['n_rows']
                    made_progress = True

        partial_trim_gid = None
        partial_trim_n = excess - dropped_aug_rows
        if partial_trim_n > 0:
            leftover = [g for cat in cats for g in by_cat[cat] if g['n_rows'] > partial_trim_n]
            leftover.sort(key=lambda x: x['n_rows'])
            assert leftover, f"Unable to balance augmented class {lab}: remaining excess={partial_trim_n}"
            partial_trim_gid = leftover[0]['gid']

        trimmed_so_far = 0
        for r in recs:
            gid = r['group_id']
            if gid in dropped_aug_gids:
                stats['dropped_v4_balance_aug'] += 1
                changelog.append({
                    'sheet': r['sheet'], 'row': r['row'], 'orig_label': r['label'], 'new_label': '',
                    'action': 'DROP', 'reason': 'v4_balance_50_50_aug_group_drop', 'text': r['text']
                })
                continue
            if gid == partial_trim_gid and trimmed_so_far < partial_trim_n:
                trimmed_so_far += 1
                stats['dropped_v4_balance_aug'] += 1
                changelog.append({
                    'sheet': r['sheet'], 'row': r['row'], 'orig_label': r['label'], 'new_label': '',
                    'action': 'DROP', 'reason': 'v4_balance_50_50_aug_partial_trim', 'text': r['text']
                })
                continue
            aug_final.append(r)

    final_rows = real_final + aug_final
    final_rows.sort(key=lambda x: (x['label'], x['priority'], x['sheet'], x['row']))
    for idx, rec in enumerate(final_rows, start=1):
        rec['id'] = f"SMS_{idx:05d}"

    write_csv(VER4_DIR / "v4_balanced.csv", final_rows, CLEAN_FIELDNAMES)

    # Audit & Assertions
    run_hygiene_assertions(final_rows, label="v4_balanced")

    n_tot = len(final_rows)
    n_scam = sum(r['label'] == 1 for r in final_rows)
    n_norm = sum(r['label'] == 0 for r in final_rows)
    n_real_scam = sum(r['label'] == 1 and r['source_type'] != 'augmented_no_source' for r in final_rows)
    n_real_norm = sum(r['label'] == 0 and r['source_type'] != 'augmented_no_source' for r in final_rows)
    n_aug_scam = sum(r['label'] == 1 and r['source_type'] == 'augmented_no_source' for r in final_rows)
    n_aug_norm = sum(r['label'] == 0 and r['source_type'] == 'augmented_no_source' for r in final_rows)

    tr_g = {r['group_id'] for r in final_rows if r['split'] == 'train'}
    va_g = {r['group_id'] for r in final_rows if r['split'] == 'val'}
    te_g = {r['group_id'] for r in final_rows if r['split'] == 'test'}
    tr_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'train' and len(r['_thai_skeleton']) >= 10}
    va_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'val' and len(r['_thai_skeleton']) >= 10}
    te_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'test' and len(r['_thai_skeleton']) >= 10}
    aug_in_eval = sum(1 for r in final_rows if r['split'] in ('val', 'test') and r['source_type'] == 'augmented_no_source')
    nonzero_hf_cols = sum(1 for col in v2.HANDCRAFTED_COLS if any(r[col] != 0 for r in final_rows))

    assert n_scam == n_norm and n_real_scam == n_real_norm and n_aug_scam == n_aug_norm
    assert len(tr_g & va_g) == 0 and len(tr_g & te_g) == 0 and len(va_g & te_g) == 0
    assert len(tr_sk & va_sk) == 0 and len(tr_sk & te_sk) == 0 and len(va_sk & te_sk) == 0
    assert aug_in_eval == 0 and nonzero_hf_cols == 25

    print("\n" + "=" * 78)
    print(f"PART B: SATI MERGED DATASET {DATASET_VERSION} (EXISTING + 2 NEW FILES)")
    print("=" * 78)
    print(f"Full Merged (no 50/50 drop): Total={len(full_rows)} | Normal={sum(r['label']==0 for r in full_rows)} | Scam={sum(r['label']==1 for r in full_rows)}")
    print(f"  Full Real-only           : Normal={n_real_0} | Scam={n_real_1} | Total={n_real_0+n_real_1}")
    print(f"\nBalanced 50/50 ({DATASET_VERSION})     : Total={n_tot} | Normal={n_norm} ({n_norm/n_tot:.2%}) | Scam={n_scam} ({n_scam/n_tot:.2%})")
    print(f"  Real-only                : Total={n_real_scam+n_real_norm} | Normal={n_real_norm} | Scam={n_real_scam}")
    print(f"  Augmented                : Total={n_aug_scam+n_aug_norm} | Normal={n_aug_norm} | Scam={n_aug_scam}")
    print("\nBreakdown by split (50/50 Balanced v4):")
    for sp in ['train', 'val', 'test']:
        sub = [r for r in final_rows if r['split'] == sp]
        sc = sum(r['label'] == 1 for r in sub)
        nm = sum(r['label'] == 0 for r in sub)
        st_cnt = Counter(r['source_type'] for r in sub)
        grps = len(set(r['group_id'] for r in sub))
        print(f"  {sp:5s}: N={len(sub):4d} (normal={nm:4d}, scam={sc:4d}, groups={grps:4d}) | {dict(st_cnt)}")
        assert sc == nm

    print("\nBreakdown by source_type x label (50/50 Balanced v4):")
    for st in ['real_sms_export', 'real_ocr', 'public_github', 'research_curated', 'augmented_no_source']:
        sc = sum(r['label'] == 1 and r['source_type'] == st for r in final_rows)
        nm = sum(r['label'] == 0 and r['source_type'] == st for r in final_rows)
        print(f"  {st:22s}: Normal={nm:4d} | Scam={sc:4d} | Total={nm+sc:4d}")

    print("\n--- HYGIENE, 50/50 & LEAKAGE CHECKS ---")
    print(f"  Group overlap train∩val={len(tr_g & va_g)}, train∩test={len(tr_g & te_g)}, val∩test={len(va_g & te_g)}")
    print(f"  Skeleton overlap train∩val={len(tr_sk & va_sk)}, train∩test={len(tr_sk & te_sk)}, val∩test={len(va_sk & te_sk)}")
    print(f"  Augmented in val/test={aug_in_eval} | Non-zero HF cols={nonzero_hf_cols}/25")
    print(f"  Outputs written to: {VER4_DIR}")
    print("\nALL ASSERTIONS PASSED!")


if __name__ == '__main__':
    build_new_batch_outputs()
    build_ver4_merged_outputs()
