"""
SATI Thai SMS Scam Dataset Builder — Version 3.0 (Exact 50/50 Normal/Scam Balanced)

Reuses the exact v2.0 cleaning, PII sanitization, 25 handcrafted features, and leak-proof
near-duplicate `group_id` clustering from `clean_and_verify_dataset.py`, then performs
group-aware stratified balancing so that Normal (0) and Scam (1) are EXACTLY 50/50 across:
  - Overall dataset (Total)
  - Real-only sourced subset (real_ocr + public_github + research_curated)
  - Augmented subset (train only, capped <= MAX_AUG_PER_GROUP)
  - Every split individually: train, val (100% real), test (100% real)

Zero group leakage across splits, zero PII, zero <#>/autofill shortcut bias.

Outputs to `dataset/ver3/`:
  - sati_dataset_cleaned_v3.csv
  - sati_dataset_ml_ready_v3.csv
  - cleaning_changelog_v3.csv
  - review_queue_v3.csv
"""

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import clean_and_verify_dataset as v2

BASE_DIR = Path(__file__).resolve().parent.parent
VER3_DIR = BASE_DIR / "ver3"
VER3_DIR.mkdir(exist_ok=True, parents=True)

XLSX_PATH = BASE_DIR / "raw" / "Dataset Scamer SMS.xlsx"
CLEAN_CSV = VER3_DIR / "sati_dataset_cleaned_v3.csv"
ML_READY_CSV = VER3_DIR / "sati_dataset_ml_ready_v3.csv"
CHANGELOG_CSV = VER3_DIR / "cleaning_changelog_v3.csv"
REVIEW_QUEUE_CSV = VER3_DIR / "review_queue_v3.csv"

DATASET_VERSION = "v3.0"
MAX_AUG_PER_GROUP = v2.MAX_AUG_PER_GROUP
RANDOM_SEED = v2.RANDOM_SEED


def select_groups_to_drop_exact(groups, target_drop_rows, rng):
    """
    Select whole groups to drop so the total dropped rows equals `target_drop_rows` EXACTLY,
    stratified round-robin by primary category so category diversity is preserved.
    Each item in `groups` is a dict: {'gid', 'n_rows', 'category'}.
    """
    if target_drop_rows <= 0:
        return set()

    by_cat = defaultdict(list)
    for g in groups:
        by_cat[g['category']].append(g)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])
        # Prefer smaller groups near the end so exact sum adjustment is effortless,
        # while keeping randomized order among same-sized groups.
        by_cat[cat].sort(key=lambda x: x['n_rows'])

    cats = sorted(by_cat.keys())
    rng.shuffle(cats)

    dropped = set()
    dropped_rows = 0
    made_progress = True
    while dropped_rows < target_drop_rows and made_progress:
        made_progress = False
        rem = target_drop_rows - dropped_rows
        for cat in cats:
            if dropped_rows >= target_drop_rows:
                break
            rem = target_drop_rows - dropped_rows
            pool = by_cat[cat]
            # Pick a group whose size fits within `rem`
            pick_idx = None
            for i, g in enumerate(pool):
                if g['n_rows'] <= rem:
                    pick_idx = i
                    break
            if pick_idx is not None:
                g = pool.pop(pick_idx)
                dropped.add(g['gid'])
                dropped_rows += g['n_rows']
                made_progress = True

    if dropped_rows != target_drop_rows:
        raise RuntimeError(f"Could not hit exact target_drop_rows={target_drop_rows} (got {dropped_rows})")
    return dropped


def split_real_groups_exact(real_groups, target_test, target_val, rng):
    """
    Stratified Group Split of real groups for ONE label into test / val / train
    so that test has EXACTLY `target_test` rows and val has EXACTLY `target_val` rows,
    stratified proportionally by primary source_type.
    Each item in `real_groups` is a dict: {'gid', 'source_type', 'n_real'}.
    """
    by_src = defaultdict(list)
    for item in real_groups:
        by_src[item['source_type']].append(item)

    total_rows = sum(x['n_real'] for x in real_groups)
    target_train = total_rows - target_test - target_val

    test_gids, val_gids, train_gids = set(), set(), set()
    test_items, val_items, train_items = [], [], []

    for src, items in sorted(by_src.items()):
        items = list(items)
        rng.shuffle(items)
        items.sort(key=lambda x: x['n_real'], reverse=True)
        src_total = sum(x['n_real'] for x in items)
        src_t_test = src_total * (target_test / total_rows)
        src_t_val = src_total * (target_val / total_rows)
        src_t_train = src_total * (target_train / total_rows)
        c_test = c_val = c_train = 0

        for it in items:
            n = it['n_real']
            d_test = src_t_test - c_test
            d_val = src_t_val - c_val
            d_train = src_t_train - c_train
            if d_test >= d_val and d_test >= d_train and c_test < src_t_test:
                test_items.append(it)
                c_test += n
            elif d_val >= d_train and c_val < src_t_val:
                val_items.append(it)
                c_val += n
            else:
                train_items.append(it)
                c_train += n

    # Exact row-count tuning using singleton groups (size == 1) between splits
    def move_one(src_list, dst_list):
        for i in range(len(src_list) - 1, -1, -1):
            if src_list[i]['n_real'] == 1:
                dst_list.append(src_list.pop(i))
                return True
        return False

    while sum(x['n_real'] for x in test_items) > target_test:
        assert move_one(test_items, train_items), "No singleton to move from test -> train"
    while sum(x['n_real'] for x in test_items) < target_test:
        assert move_one(train_items, test_items), "No singleton to move from train -> test"
    while sum(x['n_real'] for x in val_items) > target_val:
        assert move_one(val_items, train_items), "No singleton to move from val -> train"
    while sum(x['n_real'] for x in val_items) < target_val:
        assert move_one(train_items, val_items), "No singleton to move from train -> val"

    test_gids = {x['gid'] for x in test_items}
    val_gids = {x['gid'] for x in val_items}
    train_gids = {x['gid'] for x in train_items}
    assert sum(x['n_real'] for x in test_items) == target_test
    assert sum(x['n_real'] for x in val_items) == target_val
    assert sum(x['n_real'] for x in train_items) == target_train
    return test_gids, val_gids, train_gids


def main():
    sheets = v2.read_xlsx(XLSX_PATH)
    changelog = []
    candidates = []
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

            # 1. Explicit drop rules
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

            # 2. Thai SMS scope rule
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

            # 3. Relabel rules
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

            # 4. Shared preprocessing + 25 handcrafted features BEFORE PII masking
            raw_norm = v2.normalize_preprocessing(raw_text)
            if raw_norm != re.sub(r'\s+', ' ', raw_text).strip():
                stats['autofill_stripped'] += 1

            hf_feats = v2.extract_handcrafted_25(raw_norm)
            safe_text = v2.sanitize_text_pii(raw_norm)
            if safe_text != raw_norm:
                stats['pii_sanitized_in_text'] += 1

            masked = v2.mask_text_v2(raw_norm)
            tmpl_id, _ = v2.make_template_id(masked)

            if src_ref in v2.FLAGGED_AMBIGUOUS_REFS or was_relabeled:
                label_status = 'needs_second_review'
                reviewer = 'audit_v1_pending_2nd'
            elif src_type == 'augmented_no_source':
                label_status = 'auto_augmented'
                reviewer = 'none_synthetic'
            else:
                label_status = 'auto_sourced'
                reviewer = 'source_original'

            rec = {
                'sheet': sname,
                'row': rnum,
                'text': safe_text,
                'text_masked': masked,
                'label': new_label,
                'label_name': 'scam' if new_label == 1 else 'normal',
                'category': v2.infer_category(raw_norm, new_label),
                'template_id': tmpl_id,
                'source_type': src_type,
                'source_ref': src_ref,
                'dataset_version': DATASET_VERSION,
                'label_status': label_status,
                'reviewer': reviewer,
                'evidence_ref': evidence_ref,
                'priority': v2.SOURCE_PRIORITY[src_type],
                '_raw_dedup_key': raw_norm.lower(),
                '_was_relabeled': was_relabeled,
            }
            rec.update(hf_feats)
            candidates.append(rec)

    # 5. Exact deduplication (highest priority source wins)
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

    # 6. Build leak-proof group_id across ALL remaining rows
    n_uniq_sk, n_merges, n_groups = v2.build_group_ids(deduped, jaccard_thresh=0.72, min_len=18)

    grp_labels = defaultdict(set)
    for rec in deduped:
        grp_labels[rec['group_id']].add(rec['label'])
    conflict_grps = [g for g, ls in grp_labels.items() if len(ls) > 1]
    assert len(conflict_grps) == 0, f"Cross-class group conflicts found: {conflict_grps}"

    # 7A. Group-aware 50/50 balancing on REAL-SOURCED rows
    grp_to_recs = defaultdict(list)
    for rec in deduped:
        grp_to_recs[rec['group_id']].append(rec)

    real_groups_by_label = {0: [], 1: []}
    aug_only_groups_by_label = {0: [], 1: []}

    for gid, grecs in sorted(grp_to_recs.items()):
        real_in_g = [r for r in grecs if r['source_type'] != 'augmented_no_source']
        if real_in_g:
            top_real = sorted(real_in_g, key=lambda x: x['priority'])[0]
            cat_counts = Counter(r['category'] for r in real_in_g)
            primary_cat = cat_counts.most_common(1)[0][0]
            real_groups_by_label[top_real['label']].append({
                'gid': gid,
                'label': top_real['label'],
                'source_type': top_real['source_type'],
                'n_real': len(real_in_g),
                'n_rows': len(real_in_g),
                'category': primary_cat,
            })
        else:
            lab = grecs[0]['label']
            cat_counts = Counter(r['category'] for r in grecs)
            primary_cat = cat_counts.most_common(1)[0][0]
            aug_only_groups_by_label[lab].append({
                'gid': gid,
                'label': lab,
                'n_rows': min(len(grecs), MAX_AUG_PER_GROUP),
                'category': primary_cat,
            })

    n_real_0 = sum(g['n_real'] for g in real_groups_by_label[0])
    n_real_1 = sum(g['n_real'] for g in real_groups_by_label[1])
    target_real_per_class = min(n_real_0, n_real_1)
    excess_real_scam = n_real_1 - target_real_per_class

    rng = random.Random(RANDOM_SEED)
    dropped_real_gids = set()

    if excess_real_scam > 0:
        # Preserve ALL `real_ocr` scam groups (since real_ocr has fewer scam than normal).
        # Compute per-source excess among `public_github` and `research_curated`.
        src_counts_0 = Counter()
        src_counts_1 = Counter()
        for g in real_groups_by_label[0]:
            src_counts_0[g['source_type']] += g['n_real']
        for g in real_groups_by_label[1]:
            src_counts_1[g['source_type']] += g['n_real']

        # Proportional drop across sources that have surplus scam rows
        surplus_sources = ['public_github', 'research_curated']
        raw_surplus = {s: max(src_counts_1[s] - src_counts_0[s], 0) for s in surplus_sources}
        tot_surplus = sum(raw_surplus.values())

        drop_pub = int(round(excess_real_scam * raw_surplus['public_github'] / tot_surplus))
        drop_res = excess_real_scam - drop_pub

        pub_scam_groups = [g for g in real_groups_by_label[1] if g['source_type'] == 'public_github']
        res_scam_groups = [g for g in real_groups_by_label[1] if g['source_type'] == 'research_curated']

        dropped_real_gids |= select_groups_to_drop_exact(pub_scam_groups, drop_pub, rng)
        dropped_real_gids |= select_groups_to_drop_exact(res_scam_groups, drop_res, rng)

    kept_real_groups_0 = real_groups_by_label[0]
    kept_real_groups_1 = [g for g in real_groups_by_label[1] if g['gid'] not in dropped_real_gids]
    assert sum(g['n_real'] for g in kept_real_groups_0) == target_real_per_class
    assert sum(g['n_real'] for g in kept_real_groups_1) == target_real_per_class

    # 7B. Exact 50/50 Stratified Group Split on Real Groups (test=20%, val=15%, train=65%)
    target_test_per_class = int(round(target_real_per_class * 0.20))  # 134
    target_val_per_class = int(round(target_real_per_class * 0.15))   # 100

    test_gids_0, val_gids_0, train_gids_0 = split_real_groups_exact(
        kept_real_groups_0, target_test_per_class, target_val_per_class, rng
    )
    test_gids_1, val_gids_1, train_gids_1 = split_real_groups_exact(
        kept_real_groups_1, target_test_per_class, target_val_per_class, rng
    )

    test_gids = test_gids_0 | test_gids_1
    val_gids = val_gids_0 | val_gids_1
    train_real_gids = train_gids_0 | train_gids_1

    # 7C. Filter & cap augmented rows (leak-free), then balance Augmented rows to EXACT 50/50
    real_final = []
    aug_candidates_by_label = {0: [], 1: []}
    aug_kept_per_grp = Counter()

    deduped.sort(key=lambda x: (x['priority'], x['sheet'], x['row']))
    for rec in deduped:
        gid = rec['group_id']
        is_aug = (rec['source_type'] == 'augmented_no_source')
        if gid in dropped_real_gids:
            stats['dropped_v3_balance_real_scam'] += 1
            changelog.append({
                'sheet': rec['sheet'], 'row': rec['row'], 'orig_label': rec['label'], 'new_label': '',
                'action': 'DROP', 'reason': 'v3_balance_50_50_real_scam_group_drop', 'text': rec['text']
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

    # Balance augmented rows to exact 50/50
    n_aug_0 = len(aug_candidates_by_label[0])
    n_aug_1 = len(aug_candidates_by_label[1])
    target_aug_per_class = min(n_aug_0, n_aug_1)

    aug_final = []
    for lab in (0, 1):
        recs = aug_candidates_by_label[lab]
        excess = len(recs) - target_aug_per_class
        if excess == 0:
            aug_final.extend(recs)
            continue

        # Prefer dropping whole aug-only groups (stratified by category) first,
        # keeping real-anchored train groups untouched.
        by_gid = defaultdict(list)
        for r in recs:
            by_gid[r['group_id']].append(r)

        aug_only_grps = []
        for gid, grecs in sorted(by_gid.items()):
            if gid not in train_real_gids:
                primary_cat = Counter(r['category'] for r in grecs).most_common(1)[0][0]
                aug_only_grps.append({'gid': gid, 'n_rows': len(grecs), 'category': primary_cat})

        # Sort / group round-robin drop; if exact group drop isn't possible (e.g., all remaining groups
        # have size > rem), drop whole groups until rem < min_group_size, then drop `rem` rows from one aug-only group.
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
            rem = excess - dropped_aug_rows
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

        # Handle tiny remainder (if any) by trimming rows from one remaining aug-only group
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
                stats['dropped_v3_balance_aug_scam'] += 1
                changelog.append({
                    'sheet': r['sheet'], 'row': r['row'], 'orig_label': r['label'], 'new_label': '',
                    'action': 'DROP', 'reason': 'v3_balance_50_50_aug_group_drop', 'text': r['text']
                })
                continue
            if gid == partial_trim_gid and trimmed_so_far < partial_trim_n:
                trimmed_so_far += 1
                stats['dropped_v3_balance_aug_scam'] += 1
                changelog.append({
                    'sheet': r['sheet'], 'row': r['row'], 'orig_label': r['label'], 'new_label': '',
                    'action': 'DROP', 'reason': 'v3_balance_50_50_aug_partial_trim', 'text': r['text']
                })
                continue
            aug_final.append(r)

    final_rows = real_final + aug_final
    final_rows.sort(key=lambda x: (x['label'], x['priority'], x['sheet'], x['row']))
    for idx, rec in enumerate(final_rows, start=1):
        rec['id'] = f"SMS_{idx:05d}"

    # 8. Write Outputs into dataset/ver3/
    clean_fieldnames = [
        'id', 'text', 'text_masked', 'label', 'label_name', 'category',
        'template_id', 'source_type', 'source_ref',
        'group_id', 'split', 'dataset_version', 'label_status', 'reviewer', 'evidence_ref',
    ] + v2.HANDCRAFTED_COLS

    with open(CLEAN_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=clean_fieldnames)
        w.writeheader()
        for rec in final_rows:
            w.writerow({k: rec[k] for k in clean_fieldnames})

    ml_fieldnames = [
        'id', 'text_masked', 'label', 'group_id', 'split', 'source_type',
        'label_status', 'dataset_version',
    ] + v2.HANDCRAFTED_COLS

    with open(ML_READY_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ml_fieldnames)
        w.writeheader()
        for rec in final_rows:
            w.writerow({k: rec[k] for k in ml_fieldnames})

    with open(CHANGELOG_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['sheet', 'row', 'orig_label', 'new_label', 'action', 'reason', 'text'])
        w.writeheader()
        for ch in changelog:
            w.writerow(ch)

    # 9. Review Queue for v3
    review_items = []
    seen_rev_ids = set()
    for rec in final_rows:
        if rec['label_status'] == 'needs_second_review':
            reason = 'relabeled_vs_source_ref' if rec['_was_relabeled'] else 'flagged_ambiguous_P4'
            review_items.append((reason, rec))
            seen_rev_ids.add(rec['id'])

    real_remaining = [r for r in final_rows if r['source_type'] != 'augmented_no_source' and r['id'] not in seen_rev_ids]
    by_rs = defaultdict(list)
    for r in real_remaining:
        by_rs[(r['label'], r['source_type'])].append(r)
    rng_rev = random.Random(RANDOM_SEED + 7)
    for key, lst in sorted(by_rs.items()):
        rng_rev.shuffle(lst)
        k = max(1, int(round(len(lst) * 0.15)))
        for r in lst[:k]:
            review_items.append(('kappa_15pct_sample', r))
            seen_rev_ids.add(r['id'])

    rev_fields = [
        'review_reason', 'id', 'source_type', 'source_ref', 'split', 'category',
        'current_label', 'current_label_name', 'text',
        'annotator2_label', 'annotator2_notes'
    ]
    with open(REVIEW_QUEUE_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rev_fields)
        w.writeheader()
        for reason, r in review_items:
            w.writerow({
                'review_reason': reason,
                'id': r['id'],
                'source_type': r['source_type'],
                'source_ref': r['source_ref'],
                'split': r['split'],
                'category': r['category'],
                'current_label': r['label'],
                'current_label_name': r['label_name'],
                'text': r['text'],
                'annotator2_label': '',
                'annotator2_notes': '',
            })

    # 10. AUDIT, 50/50 BALANCE & LEAK-FREE VERIFICATION SUITE
    print("=" * 78)
    print(f"SATI DATASET {DATASET_VERSION} (EXACT 50/50 BALANCED) AUDIT SUMMARY")
    print("=" * 78)
    for k, v in sorted(stats.items()):
        print(f"  {k:38s}: {v}")

    n_tot = len(final_rows)
    n_scam = sum(r['label'] == 1 for r in final_rows)
    n_norm = sum(r['label'] == 0 for r in final_rows)
    n_real_scam = sum(r['label'] == 1 and r['source_type'] != 'augmented_no_source' for r in final_rows)
    n_real_norm = sum(r['label'] == 0 and r['source_type'] != 'augmented_no_source' for r in final_rows)
    n_aug_scam = sum(r['label'] == 1 and r['source_type'] == 'augmented_no_source' for r in final_rows)
    n_aug_norm = sum(r['label'] == 0 and r['source_type'] == 'augmented_no_source' for r in final_rows)
    n_final_grps = len({r['group_id'] for r in final_rows})

    print(f"\nFinal Dataset ({DATASET_VERSION}): Total={n_tot} | Scam={n_scam} ({n_scam/n_tot:.2%}) | Normal={n_norm} ({n_norm/n_tot:.2%})")
    print(f"  Real-only : Total={n_real_scam+n_real_norm} | Scam={n_real_scam} ({n_real_scam/(n_real_scam+n_real_norm):.2%}) | Normal={n_real_norm} ({n_real_norm/(n_real_scam+n_real_norm):.2%})")
    print(f"  Augmented : Total={n_aug_scam+n_aug_norm} | Scam={n_aug_scam} ({n_aug_scam/(n_aug_scam+n_aug_norm):.2%}) | Normal={n_aug_norm} ({n_aug_norm/(n_aug_scam+n_aug_norm):.2%})")
    print(f"  Groups    : {n_final_grps} unique group_ids (from {n_uniq_sk} Thai skeletons -> {n_merges} merges)")

    print("\nBreakdown by split & source_type:")
    for sp in ['train', 'val', 'test']:
        sub = [r for r in final_rows if r['split'] == sp]
        sc = sum(r['label'] == 1 for r in sub)
        nm = sum(r['label'] == 0 for r in sub)
        st_cnt = Counter(r['source_type'] for r in sub)
        grps = len(set(r['group_id'] for r in sub))
        print(f"  {sp:5s}: N={len(sub):4d} (scam={sc:4d} [{sc/len(sub):.1%}], normal={nm:4d} [{nm/len(sub):.1%}], groups={grps:4d}) | {dict(st_cnt)}")
        assert sc == nm, f"Split {sp} is not 50/50: scam={sc}, normal={nm}"

    print("\nBreakdown by source_type x label:")
    for st in ['real_ocr', 'public_github', 'research_curated', 'augmented_no_source']:
        sc = sum(r['label'] == 1 and r['source_type'] == st for r in final_rows)
        nm = sum(r['label'] == 0 and r['source_type'] == st for r in final_rows)
        print(f"  {st:22s}: Normal={nm:4d} | Scam={sc:4d} | Total={nm+sc:4d}")

    # Leakage & Hygiene Assertions
    tr_g = {r['group_id'] for r in final_rows if r['split'] == 'train'}
    va_g = {r['group_id'] for r in final_rows if r['split'] == 'val'}
    te_g = {r['group_id'] for r in final_rows if r['split'] == 'test'}
    tr_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'train' and len(r['_thai_skeleton']) >= 10}
    va_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'val' and len(r['_thai_skeleton']) >= 10}
    te_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'test' and len(r['_thai_skeleton']) >= 10}

    aug_in_eval = sum(1 for r in final_rows if r['split'] in ('val', 'test') and r['source_type'] == 'augmented_no_source')
    phones_in_text = sum(1 for r in final_rows if v2.PHONE_RE.search(r['text']))
    hash_angle_rem = sum(1 for r in final_rows if '<#>' in r['text'] or '<#>' in r['text_masked'])
    digits_in_masked = sum(1 for r in final_rows if re.search(r'\d', re.sub(r'[345]G', '', r['text_masked'])))
    urls_in_masked = sum(1 for r in final_rows if re.search(r'https?[:/]|www\.', r['text_masked'], re.I))
    nonzero_hf_cols = sum(1 for col in v2.HANDCRAFTED_COLS if any(r[col] != 0 for r in final_rows))

    print("\n--- HYGIENE, 50/50 & LEAKAGE CHECKS ---")
    print(f"  Exact 50/50 Total / Real / Aug      : {n_scam==n_norm} / {n_real_scam==n_real_norm} / {n_aug_scam==n_aug_norm}")
    print(f"  Group overlap train∩val={len(tr_g & va_g)}, train∩test={len(tr_g & te_g)}, val∩test={len(va_g & te_g)}")
    print(f"  Skeleton overlap train∩val={len(tr_sk & va_sk)}, train∩test={len(tr_sk & te_sk)}, val∩test={len(va_sk & te_sk)}")
    print(f"  Augmented rows in val/test          : {aug_in_eval} (must be 0)")
    print(f"  Raw phone numbers remaining in text : {phones_in_text} (must be 0)")
    print(f"  Remaining <#> shortcut tokens       : {hash_angle_rem} (must be 0)")
    print(f"  Remaining digits in text_masked     : {digits_in_masked} (must be 0)")
    print(f"  Residual http/www in text_masked    : {urls_in_masked} (must be 0)")
    print(f"  Non-zero Handcrafted feature cols   : {nonzero_hf_cols}/25")
    print(f"  Outputs written to                  : {VER3_DIR}")

    assert n_scam == n_norm and n_real_scam == n_real_norm and n_aug_scam == n_aug_norm
    assert len(tr_g & va_g) == 0 and len(tr_g & te_g) == 0 and len(va_g & te_g) == 0
    assert len(tr_sk & va_sk) == 0 and len(tr_sk & te_sk) == 0 and len(va_sk & te_sk) == 0
    assert aug_in_eval == 0 and phones_in_text == 0 and hash_angle_rem == 0 and digits_in_masked == 0
    assert urls_in_masked == 0 and nonzero_hf_cols == 25
    print("\nALL ASSERTIONS PASSED!")


if __name__ == '__main__':
    main()
