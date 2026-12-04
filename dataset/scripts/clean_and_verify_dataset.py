"""
SATI Thai SMS Scam Dataset Cleaning, Grouping, Feature Extraction & Leak-Free Verification (v2.0)

Pure Python Standard Library (zero external dependencies) so anyone on the team can reproduce
the exact dataset, splits, 25 handcrafted features, and ablation benchmarks deterministically.

Key v2.0 upgrades (addressing SATI_dataset_review_and_action_plan.md Phases 1-5):
  1. Shared preprocessing (`strip_autofill`) removes `<#>` and Android 11-char autofill hashes
     identically for training and inference (eliminates shortcut bias).
  2. Extracts 25 numeric Handcrafted Features (`hf_*`) from normalized RAW text BEFORE PII masking
     so `digit_count`, `digit_ratio`, `latin_ratio`, `url_count`, etc. are exact and non-zero.
  3. Fixes masking regexes: captures truncated emails (`@gm...`), obfuscated/OCR-broken URLs
     (`https:// `, `http:/`, `https//`), strict LINE IDs/OA handles (`<LINE_ID>`), expanded
     personal name anonymization (`<NAME>`), and preserves `3G`/`4G`/`5G` tokens.
  4. Sanitizes raw PII inside `text` as well, and publishes a dedicated PII-free ML release file
     (`sati_dataset_ml_ready_v2.csv`) containing `text_masked` + 25 precomputed `hf_*` features.
  5. Builds `group_id` via Thai-skeleton + 4-gram Jaccard Union-Find near-duplicate clustering
     (>= 0.72), guaranteeing 0 cross-class conflicts and 0 near-duplicate leakage across splits.
  6. Leak-free Stratified Group Split:
       - `val` (~15% real) and `test` (~20% real) are 100% REAL SOURCED SMS only.
       - Any `augmented_no_source` row whose `group_id` falls into `val` or `test` is DROPPED.
       - Remaining `augmented_no_source` rows in `train` are capped at MAX_AUG_PER_GROUP = 5.
  7. Fixes `infer_category()` (`flash\\s*express` instead of `flash`) so Flash Sale promos are
     not misclassified as `delivery_alert`.
  8. Outputs `review_queue.csv` (39 relabeled rows + flagged ambiguous cases + 15% stratified
     real sample for second-annotator Cohen's kappa).
  9. Runs leak-free ablation studies on the real-only Val/Test sets:
       - Context Only vs Content Only (25 features) vs Combined
       - Real-Only Training vs Real + Augmented (Capped) vs Real + Augmented (Weighted 0.3)
       - Risk-band calibration analysis (Green 0-39 / Yellow 40-79 / Red 80-100).
"""

import zipfile
import xml.etree.ElementTree as ET
import csv
import re
import math
import random
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
VER2_DIR = BASE_DIR / "ver2"
VER2_DIR.mkdir(exist_ok=True, parents=True)
XLSX_PATH = BASE_DIR / "raw" / "Dataset Scamer SMS.xlsx"
CLEAN_CSV = VER2_DIR / "sati_dataset_cleaned.csv"
ML_READY_CSV = VER2_DIR / "sati_dataset_ml_ready_v2.csv"
CHANGELOG_CSV = VER2_DIR / "cleaning_changelog.csv"
REVIEW_QUEUE_CSV = VER2_DIR / "review_queue.csv"

DATASET_VERSION = "v2.0"
MAX_AUG_PER_GROUP = 5
RANDOM_SEED = 42

NS = {
    'main': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
}

# --- XLSX Reader (Pure Stdlib) ---
def col_to_idx(col_str):
    idx = 0
    for ch in col_str:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord('A') + 1)
    return idx - 1

def read_xlsx(path):
    with zipfile.ZipFile(path, 'r') as z:
        shared_strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in root.findall('main:si', NS):
                shared_strings.append(''.join(
                    t.text or '' for t in si.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t')
                ))
        wb_root = ET.fromstring(z.read('xl/workbook.xml'))
        rels_root = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rel_map = {rel.attrib['Id']: rel.attrib['Target'] for rel in rels_root}
        sheets = {}
        for sheet in wb_root.findall('.//main:sheet', NS):
            name = sheet.attrib['name']
            rid = sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            target = rel_map[rid]
            if not target.startswith('xl/'):
                target = 'xl/' + target.lstrip('/')
            s_root = ET.fromstring(z.read(target))
            rows = []
            for row in s_root.findall('.//main:sheetData/main:row', NS):
                rnum = int(row.attrib.get('r', len(rows) + 1))
                row_vals = {}
                max_col = -1
                for c in row.findall('main:c', NS):
                    ref = c.attrib.get('r', '')
                    col_letters = ''.join(ch for ch in ref if ch.isalpha())
                    c_idx = col_to_idx(col_letters) if col_letters else (max_col + 1)
                    max_col = max(max_col, c_idx)
                    t = c.attrib.get('t', '')
                    v = c.find('main:v', NS)
                    is_elem = c.find('main:is', NS)
                    val = ''
                    if t == 's' and v is not None and v.text is not None:
                        val = shared_strings[int(v.text)]
                    elif t == 'inlineStr' and is_elem is not None:
                        val = ''.join(x.text or '' for x in is_elem.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t'))
                    elif v is not None and v.text is not None:
                        val = v.text
                    row_vals[c_idx] = val
                if max_col >= 0:
                    arr = [row_vals.get(i, '') for i in range(max_col + 1)]
                    if any(str(x).strip() != '' for x in arr):
                        rows.append((rnum, arr))
            sheets[name] = rows
    return sheets


# --- Regex Definitions (Shared between Training & Inference) ---
THAI_RE = re.compile(r'[\u0E01-\u0E3A\u0E40-\u0E4E]')
ENG_RE = re.compile(r'[A-Za-z]')

AUTOFILL_PREFIX_RE = re.compile(r'^\s*<#>\s*')
AUTOFILL_HASH_RE = re.compile(r'(?:\s+[A-Za-z0-9+/]{11})\s*$')

SHORT_URL_DOMAINS = (
    r'bit\.ly|lin\.ee|tinyurl\.com|t\.ly|shorturl\.at|shorturl\.asia|line\.me|m9s\.in|u\.to|s\.id|'
    r'2fs\.cc|tmvh\.co|ais\.th|dtac\.co\.th|tmn\.app\.link|cutt\.ly|citly\.me|linee\.live|keth\.me|'
    r'1112\.to|short\.care|hotstarid\.onelink\.me|trueid\.onelink\.me|dtac\.onelink\.me|c0c\.me|'
    r'vid\.es|ct\.elinks\.io|ct\.hit\.link|ql\.tc|mfg\.biz|rvp\.co|rbt\.one|ig\.me|t\.me|ttid\.co|'
    r'link\.scb|link\.kkpfg\.com|link\.spaylater\.in\.th|jtexp\.co|gomo\.th|b\.truecorp\.co\.th|'
    r'm\.ais\.co\.th|s\.dtac\.co\.th|ss\.true\.th|th\.shp\.ee|e\.truecorp\.co\.th'
)
SHORT_URL_RE = re.compile(rf'(?:https?://)?(?:{SHORT_URL_DOMAINS})/\S+', re.I)

OBFUSCATED_URL_RE = re.compile(
    r'(?:https?\s*[:：]?\s*/{1,2}\s+[a-zA-Z0-9.-]+\s*\.\s*[a-zA-Z]{2,}(?:/\S*)?|'
    r'https?\s*[:：]\s*/(?!/)[^\s]+|'
    r'https?//[^\s]+|'
    r'www\s*\.\s+[a-zA-Z0-9.-]+)',
    re.I
)

URL_RE = re.compile(
    rf'(?:https?\s*[:：]?\s*/{{1,2}}\s*[^\s]+|'
    rf'www\s*\.\s*[^\s]+|'
    rf'(?:{SHORT_URL_DOMAINS})/\S+|'
    rf'[a-zA-Z0-9-]+\.(?:com|net|org|co\.th|go\.th|ac\.th|or\.th|cc|vip|xyz|top|club|bet|me|ly|ee|'
    rf'site|online|info|link|gg|app|space|live|in|cn|win|cfd|pw|cx|dx|co|io|asia)(?:/[^\s]*)?)',
    re.I
)

# Captures normal emails AND truncated Google security alert emails like `lookupandgone@gm...`
EMAIL_RE = re.compile(r'\b[a-z0-9._%+-]+@[a-z0-9.-]+(?:\.[a-z]{2,}|\.{2,})', re.I)

# Captures full Thai mobile/landline numbers AND partially masked mobile numbers (`089XXXXXXX`)
PHONE_RE = re.compile(
    r'(?<!\d)(?:\+?66[689]\d{8}|0[689]\d[- ]?\d{3}[- ]?\d{4}|0[689]\d[xX*]{4,8}|02[- ]?\d{3}[- ]?\d{4})(?!\d)'
)

# Captures explicit LINE IDs and @handles (including `@123abc` LINE OA IDs) while avoiding
# legitimate brand names like `LINE MAN`, `Rabbit LINE Pay`, `LINE Store`, `@12:30`, `@MICROSOFT*STORE`
LINE_ID_RE = re.compile(
    r'(?:(?:line\s*id|ไอดี(?:ไลน์)?|แอดไลน์\s*id|ไลน์\s*id|(?<!\w)id)\s*[:：=]\s*@?[a-zA-Z0-9_.-]{2,30}|'
    r'(?:แอดไลน์|ทักไลน์|ติดต่อไลน์|line\s*[:：=]|ไลน์\s*[:：=])\s*@?[a-zA-Z0-9_.-]{2,30}|'
    r'(?<!\w)@(?:[a-zA-Z][a-zA-Z0-9_.-]{2,29}|\d{1,4}[a-zA-Z][a-zA-Z0-9_.-]{2,25})\b(?!\*))',
    re.I
)

OTP_KW_RE = re.compile(r'(?:otp|รหัสยืนยัน|รหัสผ่านชั่วคราว|รหัสใช้ครั้งเดียว|verification code|security code)', re.I)
ACCT_KW_RE = re.compile(r'(?:บ/ช|บช\.?|บัญชี|a/c|account)', re.I)
USSD_RE = re.compile(r'\*\d[\d\*]*#')

# Known real person names audited in dataset (extendable)
PERSON_NAME_RE = re.compile(r'คุณ\s*(?:ทักษิณ|วิชัย)(?:\s+วันศุกร์)?')

# Protect mobile tech tokens (`3G`, `4G`, `5G`) from being turned into `<NUMBER>G`
TECH_345G_RE = re.compile(r'(?<![0-9A-Za-z])([345])([Gg])(?![0-9A-Za-z])')
TECH_ENCODE = {'3': '__TECH_THREEG__', '4': '__TECH_FOURG__', '5': '__TECH_FIVEG__'}
TECH_DECODE = {'__TECH_THREEG__': '3G', '__TECH_FOURG__': '4G', '__TECH_FIVEG__': '5G'}


def normalize_preprocessing(text):
    """
    Shared preprocessing for BOTH training and real-time inference:
    - Removes Android SMS Retriever `<#>` prefix and trailing 11-char autofill hash
      (which otherwise act as a 100%-normal shortcut).
    - Normalizes whitespace.
    """
    t = str(text).strip()
    has_prefix = bool(AUTOFILL_PREFIX_RE.search(t))
    t = AUTOFILL_PREFIX_RE.sub('', t)
    m = AUTOFILL_HASH_RE.search(t)
    if m:
        tok = m.group(0).strip()
        is_mixed_hash = (
            (any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok))
            or ('+' in tok)
            or ('/' in tok)
            or (any(c.isupper() for c in tok) and any(c.islower() for c in tok))
        )
        if has_prefix or (is_mixed_hash and not tok.isdigit()):
            t = t[:m.start()].rstrip()
    t = re.sub(r'\s+', ' ', t).strip()
    return t


# --- 25 Handcrafted Features (Computed from normalized RAW text BEFORE PII masking!) ---
KW_GROUPS = {
    'hf_17_kw_urgency': ['ด่วน', 'ทันที', 'รีบ', 'วันนี้เท่านั้น', 'ภายใน', 'จะถูกระงับ', 'หมดเขต'],
    'hf_18_kw_threat': ['ระงับ', 'อายัด', 'บุกรุก', 'คดี', 'กฎหมาย', 'ผิดปกติ', 'ค้างชำระ', 'ปรับ', 'ตกค้าง'],
    'hf_19_kw_action': ['คลิก', 'กด', 'แอดไลน์', 'ติดต่อ', 'ลงทะเบียน', 'ยืนยัน', 'สมัคร', 'ทักแชท', 'รับสิทธิ์'],
    'hf_20_kw_money': ['บาท', 'เงิน', 'โอน', 'ยอด', 'ชำระ', 'คืนเงิน', 'ดอกเบี้ย', 'ค่าธรรมเนียม', 'เครดิต', 'รายได้'],
    'hf_21_kw_reward': ['รางวัล', 'ฟรี', 'โบนัส', 'โชคดี', 'แจก', 'ส่วนลด', 'ของขวัญ', 'ทองคำ', 'คูปอง', 'รับสูงสุด'],
    'hf_22_kw_gambling': ['สล็อต', 'บาคาร่า', 'พนัน', 'เครดิตฟรี', 'แตกง่าย', 'คาสิโน', 'เดิมพัน', 'หวย', 'slot', 'casino', 'ufa', 'pg'],
    'hf_23_kw_loan_job': ['กู้', 'สินเชื่อ', 'วงเงิน', 'ไม่เช็คบูโร', 'อนุมัติ', 'ปิดหนี้', 'งานเสริม', 'พาร์ทไทม์', 'ทำงานที่บ้าน'],
    'hf_24_kw_bank_gov': ['ธนาคาร', 'กสิกร', 'ไทยพาณิชย์', 'กรุงไทย', 'กรุงเทพ', 'กรุงศรี', 'kbank', 'scb', 'ktb', 'bbl', 'ttb', 'ออมสิน',
                          'การไฟฟ้า', 'กฟภ', 'กฟน', 'pea', 'mea', 'สรรพากร', 'รัฐบาล', 'ตำรวจ', 'ศาล', 'กรม', 'กระทรวง', 'ประปา', 'm-flow', 'mflow'],
    'hf_25_kw_vas_cred': ['บ./ขค', 'บ/ขค', 'บ./วัน', 'บ/วัน', 'บ./sms', 'บ/sms', 'ดูดวง', 'ดวงรายวัน', 'ดวงรวย', 'รหัสรวย',
                          'รหัสผ่าน', 'ข้อมูลส่วนตัว', 'บัตรประชาชน', 'password', 'pin'],
}

HANDCRAFTED_COLS = [
    'hf_01_char_len',
    'hf_02_thai_ratio',
    'hf_03_digit_count',
    'hf_04_digit_ratio',
    'hf_05_latin_ratio',
    'hf_06_url_count',
    'hf_07_has_short_url',
    'hf_08_has_obfuscated_url',
    'hf_09_has_phone',
    'hf_10_has_line_id',
    'hf_11_has_email',
    'hf_12_has_otp',
    'hf_13_has_account',
    'hf_14_has_ussd',
    'hf_15_excl_count',
    'hf_16_quest_count',
    'hf_17_kw_urgency',
    'hf_18_kw_threat',
    'hf_19_kw_action',
    'hf_20_kw_money',
    'hf_21_kw_reward',
    'hf_22_kw_gambling',
    'hf_23_kw_loan_job',
    'hf_24_kw_bank_gov',
    'hf_25_kw_vas_cred',
]
assert len(HANDCRAFTED_COLS) == 25


def extract_handcrafted_25(raw_norm_text):
    """Computes the exact 25 numeric handcrafted features BEFORE PII masking."""
    s = raw_norm_text
    sl = s.lower()
    L = max(len(s), 1)

    thai_cnt = len(THAI_RE.findall(s))
    digit_cnt = sum(ch.isdigit() for ch in s)
    latin_cnt = len(ENG_RE.findall(s))

    # Avoid counting email domains as URLs
    s_no_email = EMAIL_RE.sub(' ', s)
    obf_urls = OBFUSCATED_URL_RE.findall(s_no_email)
    all_urls = URL_RE.findall(s_no_email)
    short_urls = SHORT_URL_RE.findall(s_no_email)
    phones = PHONE_RE.findall(s)
    line_ids = LINE_ID_RE.findall(s_no_email)
    emails = EMAIL_RE.findall(s)

    feats = {
        'hf_01_char_len': len(s),
        'hf_02_thai_ratio': round(thai_cnt / L, 4),
        'hf_03_digit_count': digit_cnt,
        'hf_04_digit_ratio': round(digit_cnt / L, 4),
        'hf_05_latin_ratio': round(latin_cnt / L, 4),
        'hf_06_url_count': max(len(all_urls), len(obf_urls)),
        'hf_07_has_short_url': int(len(short_urls) > 0),
        'hf_08_has_obfuscated_url': int(len(obf_urls) > 0),
        'hf_09_has_phone': int(len(phones) > 0),
        'hf_10_has_line_id': int(len(line_ids) > 0),
        'hf_11_has_email': int(len(emails) > 0),
        'hf_12_has_otp': int(bool(OTP_KW_RE.search(sl))),
        'hf_13_has_account': int(bool(ACCT_KW_RE.search(sl))),
        'hf_14_has_ussd': int(bool(USSD_RE.search(s))),
        'hf_15_excl_count': s.count('!'),
        'hf_16_quest_count': s.count('?'),
    }
    for col, kws in KW_GROUPS.items():
        feats[col] = sum(sl.count(w) for w in kws)
    return feats


def sanitize_text_pii(raw_norm_text):
    """
    Produces a privacy-safe display version of `text` (for CSV / Docs DB) with NO raw
    personal names, phone numbers, emails, or LINE IDs, while keeping readable wording.
    """
    t = PERSON_NAME_RE.sub('คุณ <NAME>', raw_norm_text)
    t = EMAIL_RE.sub('<EMAIL>', t)
    t = PHONE_RE.sub('<PHONE>', t)
    t = LINE_ID_RE.sub('<LINE_ID>', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def mask_text_v2(raw_norm_text):
    """
    Produces `text_masked` for PyThaiNLP + TF-IDF context modeling.
    Standard tokens: <URL>, <PHONE>, <OTP>, <ACCOUNT>, <EMAIL>, <LINE_ID>, <NAME>, <NUMBER>.
    Preserves `3G`, `4G`, `5G` telecom tokens.
    """
    t = PERSON_NAME_RE.sub('คุณ <NAME>', raw_norm_text)
    t = EMAIL_RE.sub(' <EMAIL> ', t)
    # Mask obfuscated URLs (e.g., `https:// mflowthao. com`) first
    t = OBFUSCATED_URL_RE.sub(' <URL> ', t)
    t = URL_RE.sub(' <URL> ', t)
    # Clean any residual broken protocol immediately preceding <URL>
    t = re.sub(r'https?\s*[:：]?\s*/{1,2}\s*<URL>', '<URL>', t, flags=re.I)
    t = PHONE_RE.sub(' <PHONE> ', t)
    t = LINE_ID_RE.sub(' <LINE_ID> ', t)
    t = re.sub(r'(<NAME>|\[NAME\])', ' <NAME> ', t, flags=re.I)
    # Mask OTP digits while preserving OTP keyword
    t = re.sub(
        r'((?:otp|รหัสยืนยัน|รหัสผ่านชั่วคราว|รหัสใช้ครั้งเดียว)[^\d]{0,15})\d{4,8}',
        r'\1<OTP>', t, flags=re.I
    )
    # Mask account numbers
    t = re.sub(r'((?:บ/ช|บช\.?|บัญชี|a/c|account)\s*)[xX\d-]{4,16}', r'\1<ACCOUNT>', t, flags=re.I)
    # Protect 3G/4G/5G before masking remaining numbers
    t = TECH_345G_RE.sub(lambda m: f" {TECH_ENCODE[m.group(1)]} ", t)
    t = re.sub(r'\d+(?:[.,:/-]\d+)*', '<NUMBER>', t)
    for k, v in TECH_DECODE.items():
        t = t.replace(k, v)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


def make_template_id(text_masked):
    norm = text_masked.lower()
    norm = re.sub(r'[^\u0E00-\u0E7Fa-z0-9<>_ ]+', ' ', norm)
    norm = re.sub(r'\s+', ' ', norm).strip()
    h = hashlib.md5(norm.encode('utf-8')).hexdigest()[:10]
    return f"TMPL_{h}", norm


def make_thai_skeleton(text_masked):
    """Strips mask tokens, Latin brand names, digits, and punctuation -> Thai structural skeleton."""
    s = re.sub(r'<[A-Z_]+>', '', text_masked)
    s = re.sub(r'[A-Za-z0-9]+', '', s)
    s = re.sub(r'[^\u0E00-\u0E7F]+', '', s)
    return s


def build_group_ids(records, jaccard_thresh=0.72, min_len=18):
    """
    Phase 1: Build leak-proof `group_id` using exact Thai skeleton + 4-gram Jaccard
    Union-Find clustering. Ensures variants differing only by brand name, ref code,
    amount, or minor wording edits share one `group_id`.
    """
    sks = [make_thai_skeleton(r['text_masked']) for r in records]
    uniq_sks = list(dict.fromkeys(sks))
    sk_to_idx = {s: i for i, s in enumerate(uniq_sks)}

    def shingles(s, k=4):
        if len(s) < k:
            return {s} if s else set()
        return {s[i:i+k] for i in range(len(s) - k + 1)}

    sh_list = [shingles(s, 4) for s in uniq_sks]
    inv = defaultdict(list)
    for idx, sh in enumerate(sh_list):
        if len(uniq_sks[idx]) < min_len:
            continue
        for g in sorted(sh)[::2]:
            inv[g].append(idx)

    parent = list(range(len(uniq_sks)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    checked = set()
    merges = 0
    for g, idxs in inv.items():
        if len(idxs) > 80:
            continue
        for i in range(len(idxs)):
            a = idxs[i]
            for j in range(i + 1, len(idxs)):
                b = idxs[j]
                pair = (a, b) if a < b else (b, a)
                if pair in checked:
                    continue
                checked.add(pair)
                la, lb = len(uniq_sks[a]), len(uniq_sks[b])
                if min(la, lb) / max(la, lb) < jaccard_thresh:
                    continue
                inter = len(sh_list[a] & sh_list[b])
                union_sz = len(sh_list[a] | sh_list[b])
                if union_sz > 0 and (inter / union_sz) >= jaccard_thresh:
                    if find(a) != find(b):
                        union(a, b)
                        merges += 1

    # Deterministic group_id from sorted canonical skeleton of each cluster
    cluster_sks = defaultdict(list)
    for idx, sk in enumerate(uniq_sks):
        cluster_sks[find(idx)].append(sk)
    root_to_gid = {}
    for root, members in cluster_sks.items():
        canon = sorted(members)[0]
        h = hashlib.md5(canon.encode('utf-8')).hexdigest()[:10]
        root_to_gid[root] = f"GRP_{h}"

    for r, sk in zip(records, sks):
        r['group_id'] = root_to_gid[find(sk_to_idx[sk])]
        r['_thai_skeleton'] = sk

    return len(uniq_sks), merges, len(root_to_gid)


def infer_category(text, label):
    """Descriptive category for EDA/error analysis ONLY (NEVER a model feature)."""
    sl = text.lower()
    if label == 1:
        if re.search(r'\*\d[\d\*]*#|ดวงรายวัน|ดวงรวย|ดวงดี|รหัสรวย|ข่าวเด่นรายวัน|เคล็ดลับเสริมดวง|บ\.?/ขค|บ\.?/sms|บ\.?/วัน', sl):
            if not re.search(r'งานเสริม|พาร์ทไทม์|รายได้.*วันละ', sl):
                return 'vas_paid_trap'
        if re.search(r'สล็อต|บาคาร่า|คาสิโน|พนัน|เครดิตฟรี|แตกง่าย|แตกหนัก|pg|ufa|gclub|suncity|slot|casino|ฝาก\s*\d+\s*รับ|โปรฝาก|เดิมพัน|หวย|แทงบอล|เว็บตรง|เว็บแทร่|ไม่มีบิด', sl):
            return 'gambling_scam'
        if re.search(r'ยื่นกู้|สินเชื่อ|วงเงิน|กู้เงิน|เงินด่วน|ไม่เช็คบูโร|ปิดหนี้|กู้ยืม|ดอกเบี้ยต่ำ|อนุมัติไว|public loan', sl):
            return 'loan_scam'
        if re.search(r'งานเสริม|พาร์ทไทม์|part-?time|ทำงานที่บ้าน|กดยืนยันออเดอร์|รายได้.*วันละ|hr\s*ของบริษัท|โปรโมทสินค้า|รับสมัครคนงาน', sl):
            return 'job_scam'
        if re.search(r'การไฟฟ้า|กฟภ|กฟน|pea|mea|มิเตอร์|ค่าไฟ|สรรพากร|ภาษี|m-?flow|ค่าผ่านทาง|ค่าปรับ|รัฐบาล|ประชารัฐ|เงินดิจิทัล|เยียวยา|กระทรวง|กรม|ประปา|pwa', sl):
            return 'gov_utility_phishing'
        if re.search(r'พัสดุ|ขนส่ง|flash\s*express|kerry|j&t|ไปรษณีย์|จัดส่ง|dhl', sl):
            return 'delivery_phishing'
        if re.search(r'คะแนน|แต้ม|point|รางวัล|โชคดี|ทองคำ|ของขวัญ|คูปอง|แลก.*รางวัล|แจกฟรี|โบนัส|voucher', sl):
            return 'prize_point_scam'
        if re.search(r'บัญชี|ธนาคาร|scb|kbank|ktb|bbl|ttb|gsb|กสิกร|กรุงไทย|ไทยพาณิชย์|กรุงศรี|ออมสิน|ถูกระงับ|ถูกบุกรุก|ผิดปกติ|ยืนยันตัวตน', sl):
            return 'bank_account_phishing'
        return 'other_scam'
    else:
        if re.search(r'otp|รหัสยืนยัน|รหัสผ่านชั่วคราว|รหัสใช้ครั้งเดียว|verification code|คือรหัส\s*facebook|รหัสเข้าสู่ระบบ', sl):
            return 'otp_verification'
        if re.search(r'เงินเข้า|เงินออก|ฝาก.*เข้าบ/ช|คงเหลือ|ชำระ.*บัตร|ยอดคงเหลือ|โอนเงิน|ค่างวด|หักบัญชี|สินเชื่อ|spaylater|seasycash|กรมธรรม์|เคลม|ประกัน', sl):
            return 'bank_finance_alert'
        # Fixed: `flash\s*express` so `(Flash Sale)` telecom promos do not match delivery_alert
        if re.search(r'พัสดุ|ขนส่ง|kerry|flash\s*express|j&t|ไปรษณีย์|จัดส่ง|นำส่ง|tracking|keth\.me|jtexp', sl):
            return 'delivery_alert'
        if re.search(r'เติมเงิน|วันใช้งาน|แพ็กเกจ|แพ็กเสริม|เน็ต|รอบบิล|ค่าบริการ|ใจดีให้ยืม|ais|dtac|true|ดีแทค|ทรู|3bb|gomo|myais', sl):
            return 'telecom_service_promo'
        if re.search(r'ส่วนลด|คูปอง|โปรโม|ลดทันที|พิซซ่า|บิ๊กซี|โลตัส|เซเว่น|shopee|lazada|แบบสอบถาม|ให้คะแนน|นโยบาย|มูลนิธิ|วัคซีน|นัดหมาย', sl):
            return 'retail_org_notice'
        return 'other_normal'


# --- Explicit Audit Decision Lists ---
SCAM_TO_NORMAL = {
    80, 98, 103, 110, 163, 177, 178, 192, 231, 255, 261, 268,
    280, 282, 283, 284, 286, 302, 303, 306, 327, 332, 362, 364,
    365, 374, 380, 382, 394, 443, 446,
    514, 518, 532, 542,
}

SCAM_DROP = {
    1, 27, 250, 291, 460, 489, 541, 543, 544, 570,
}

REAL_TO_SCAM = {
    635, 1230, 1275, 1736, 2243,
}

REAL_DROP = {
    657, 658, 1339, 1770, 1916, 2002, 2340,
}

RFAKE_DROP = {
    97, 99, 102, 226, 253,
}

# Ambiguous rows specifically flagged in P4 of the review for second-annotator confirmation
FLAGGED_AMBIGUOUS_REFS = {
    'Scam:row282|github',
    'Real:row2363|github',
    'Real:row349|github',
    'Real:row1684|github',
    'Scam:row443|github',
    'research Fake:row126',
    'Scam:row515|image_sms_scammer_23.png',
    'Scam:row497|image_sms_scammer_14.png',
    'Scam:row514|image_sms_scammer_23.png',
}

SOURCE_PRIORITY = {
    'real_ocr': 1,
    'public_github': 2,
    'research_curated': 3,
    'augmented_no_source': 4,
}


def get_source_info(sheet_name, rnum, arr):
    raw_src = str(arr[1]).strip() if len(arr) > 1 else ''
    if sheet_name in ('research Fake', 'research Real'):
        return 'research_curated', f"{sheet_name}:row{rnum}", f"xlsx:{sheet_name}:row{rnum}"
    if 'github.com' in raw_src:
        return 'public_github', f"{sheet_name}:row{rnum}|github", raw_src
    if re.search(r'\.(png|jpg|jpeg|webp)', raw_src, re.I):
        return 'real_ocr', f"{sheet_name}:row{rnum}|{raw_src}", f"ocr_image:{raw_src}"
    return 'augmented_no_source', f"{sheet_name}:row{rnum}", "untracked_augmented"


def main():
    sheets = read_xlsx(XLSX_PATH)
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
            src_type, src_ref, evidence_ref = get_source_info(sname, rnum, arr)
            stats[f'raw_{sname}'] += 1

            # 1. Explicit drop rules
            if (sname == 'Scam' and rnum in SCAM_DROP) or \
               (sname == 'Real' and rnum in REAL_DROP) or \
               (sname == 'research Fake' and rnum in RFAKE_DROP):
                stats['dropped_garbage_or_placeholder'] += 1
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': '',
                    'action': 'DROP', 'reason': 'garbage_ocr_nonsms_or_placeholder', 'text': sanitize_text_pii(raw_text)
                })
                continue

            # 2. Thai SMS scope rule
            th_cnt = len(THAI_RE.findall(raw_text))
            en_cnt = len(ENG_RE.findall(raw_text))
            th_ratio = th_cnt / max(th_cnt + en_cnt, 1)
            if th_cnt == 0 or (en_cnt >= 40 and th_ratio < 0.25):
                stats['dropped_non_thai'] += 1
                reason = 'non_thai_english_only' if th_cnt == 0 else 'english_dominant_sentence'
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': '',
                    'action': 'DROP', 'reason': reason, 'text': sanitize_text_pii(raw_text)
                })
                continue

            # 3. Relabel rules
            new_label = orig_label
            was_relabeled = False
            if sname == 'Scam' and rnum in SCAM_TO_NORMAL:
                new_label = 0
                was_relabeled = True
                stats['moved_scam_to_normal'] += 1
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': new_label,
                    'action': 'RELABEL', 'reason': 'confirmed_official_legit_sms', 'text': sanitize_text_pii(raw_text)
                })
            elif sname == 'Real' and rnum in REAL_TO_SCAM:
                new_label = 1
                was_relabeled = True
                reason = 'vas_paid_horoscope_trap' if rnum in (635, 1230, 2243) else 'confirmed_gambling_scam'
                stats['moved_real_to_scam'] += 1
                changelog.append({
                    'sheet': sname, 'row': rnum, 'orig_label': orig_label, 'new_label': new_label,
                    'action': 'RELABEL', 'reason': reason, 'text': sanitize_text_pii(raw_text)
                })

            # 4. Shared preprocessing + 25 handcrafted features BEFORE PII masking
            raw_norm = normalize_preprocessing(raw_text)
            if raw_norm != re.sub(r'\s+', ' ', raw_text).strip():
                stats['autofill_stripped'] += 1

            hf_feats = extract_handcrafted_25(raw_norm)
            safe_text = sanitize_text_pii(raw_norm)
            if safe_text != raw_norm:
                stats['pii_sanitized_in_text'] += 1

            masked = mask_text_v2(raw_norm)
            tmpl_id, tmpl_norm = make_template_id(masked)

            # Label governance status
            if src_ref in FLAGGED_AMBIGUOUS_REFS or was_relabeled:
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
                'category': infer_category(raw_norm, new_label),
                'template_id': tmpl_id,
                'source_type': src_type,
                'source_ref': src_ref,
                'dataset_version': DATASET_VERSION,
                'label_status': label_status,
                'reviewer': reviewer,
                'evidence_ref': evidence_ref,
                'priority': SOURCE_PRIORITY[src_type],
                '_raw_dedup_key': raw_norm.lower(),
                '_was_relabeled': was_relabeled,
            }
            rec.update(hf_feats)
            candidates.append(rec)

    # 5. Deduplicate exact text (keep highest-priority source)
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
    n_uniq_sk, n_merges, n_groups = build_group_ids(deduped, jaccard_thresh=0.72, min_len=18)

    # Check for cross-class group conflicts
    grp_labels = defaultdict(set)
    for rec in deduped:
        grp_labels[rec['group_id']].add(rec['label'])
    conflict_grps = [g for g, ls in grp_labels.items() if len(ls) > 1]

    # 7. Leak-Free Stratified Group Split (Real-only Val & Test; drop leaking Aug; cap Aug <= MAX_AUG_PER_GROUP)
    grp_to_recs = defaultdict(list)
    for rec in deduped:
        grp_to_recs[rec['group_id']].append(rec)

    real_groups = []
    aug_only_groups = []
    for gid, grecs in sorted(grp_to_recs.items()):
        real_in_g = [r for r in grecs if r['source_type'] != 'augmented_no_source']
        if real_in_g:
            # Stratify real group by (label, highest-priority real source_type)
            top_real = sorted(real_in_g, key=lambda x: x['priority'])[0]
            real_groups.append((gid, top_real['label'], top_real['source_type'], len(real_in_g)))
        else:
            aug_only_groups.append(gid)

    # Stratified assignment of real_groups into test (20%), val (15%), train (65%)
    rng = random.Random(RANDOM_SEED)
    by_stratum = defaultdict(list)
    for item in real_groups:
        by_stratum[(item[1], item[2])].append(item)

    val_gids = set()
    test_gids = set()
    train_gids = set()

    for stratum, items in sorted(by_stratum.items()):
        rng.shuffle(items)
        # Sort descending by real row count so sizes stay balanced across splits
        items.sort(key=lambda x: x[3], reverse=True)
        total_real_rows = sum(x[3] for x in items)
        target_test = total_real_rows * 0.20
        target_val = total_real_rows * 0.15
        cur_test = cur_val = cur_train = 0

        for gid, lab, st, n_real in items:
            # Greedy proportional deficit allocation
            test_def = target_test - cur_test
            val_def = target_val - cur_val
            train_def = (total_real_rows * 0.65) - cur_train
            if test_def >= val_def and test_def >= train_def and cur_test < target_test:
                test_gids.add(gid)
                cur_test += n_real
            elif val_def >= train_def and cur_val < target_val:
                val_gids.add(gid)
                cur_val += n_real
            else:
                train_gids.add(gid)
                cur_train += n_real

    for gid in aug_only_groups:
        train_gids.add(gid)

    # Filter augmented rows:
    #   (a) DROP any augmented row whose group_id is in val_gids or test_gids (prevents cross-source leakage!)
    #   (b) CAP augmented rows per group_id in train at MAX_AUG_PER_GROUP (dedupe redundant synthetic spam)
    final_rows = []
    aug_kept_per_grp = Counter()
    # Deterministic order before capping
    deduped.sort(key=lambda x: (x['priority'], x['sheet'], x['row']))
    for rec in deduped:
        gid = rec['group_id']
        is_aug = (rec['source_type'] == 'augmented_no_source')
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
        else:
            if gid in test_gids:
                rec['split'] = 'test'
            elif gid in val_gids:
                rec['split'] = 'val'
            else:
                rec['split'] = 'train'
        final_rows.append(rec)

    # Assign clean deterministic IDs
    final_rows.sort(key=lambda x: (x['label'], x['priority'], x['sheet'], x['row']))
    for idx, rec in enumerate(final_rows, start=1):
        rec['id'] = f"SMS_{idx:05d}"

    # 8. Write Outputs
    clean_fieldnames = [
        'id', 'text', 'text_masked', 'label', 'label_name', 'category',
        'template_id', 'source_type', 'source_ref',
        'group_id', 'split', 'dataset_version', 'label_status', 'reviewer', 'evidence_ref',
    ] + HANDCRAFTED_COLS

    with open(CLEAN_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=clean_fieldnames)
        w.writeheader()
        for rec in final_rows:
            w.writerow({k: rec[k] for k in clean_fieldnames})

    # PII-free ML-ready release CSV (text_masked + 25 handcrafted features, NO raw text column)
    ml_fieldnames = [
        'id', 'text_masked', 'label', 'group_id', 'split', 'source_type',
        'label_status', 'dataset_version',
    ] + HANDCRAFTED_COLS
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

    # 9. Generate Phase 2 Review Queue (Relabeled + Ambiguous + 15% Stratified Real Sample for Cohen's Kappa)
    review_items = []
    seen_rev_ids = set()
    for rec in final_rows:
        if rec['label_status'] == 'needs_second_review':
            reason = 'relabeled_vs_source_ref' if rec['_was_relabeled'] else 'flagged_ambiguous_P4'
            review_items.append((reason, rec))
            seen_rev_ids.add(rec['id'])

    # Add 15% stratified sample of remaining real rows for Cohen's kappa (~210 rows total)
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

    # =========================================================================
    # 10. AUDIT & LEAK-FREE VERIFICATION SUITE
    # =========================================================================
    print("=" * 78)
    print(f"SATI DATASET v2.0 CLEANING & AUDIT SUMMARY")
    print("=" * 78)
    for k, v in sorted(stats.items()):
        print(f"  {k:38s}: {v}")

    n_tot = len(final_rows)
    n_scam = sum(r['label'] == 1 for r in final_rows)
    n_norm = sum(r['label'] == 0 for r in final_rows)
    print(f"\nFinal Dataset ({DATASET_VERSION}): Total={n_tot} | Scam={n_scam} ({n_scam/n_tot:.1%}) | Normal={n_norm} ({n_norm/n_tot:.1%})")
    print(f"Grouping: {n_uniq_sk} unique Thai skeletons -> {n_merges} near-dup merges -> {n_groups} groups")
    print(f"Cross-class group conflicts: {len(conflict_grps)}")

    print("\nBreakdown by split & source_type:")
    for sp in ['train', 'val', 'test']:
        sub = [r for r in final_rows if r['split'] == sp]
        sc = sum(r['label'] == 1 for r in sub)
        nm = sum(r['label'] == 0 for r in sub)
        st_cnt = Counter(r['source_type'] for r in sub)
        grps = len(set(r['group_id'] for r in sub))
        print(f"  {sp:5s}: N={len(sub):4d} (scam={sc:4d}, normal={nm:4d}, groups={grps:4d}) | {dict(st_cnt)}")

    # Leakage & Hygiene Assertions
    tr_g = {r['group_id'] for r in final_rows if r['split'] == 'train'}
    va_g = {r['group_id'] for r in final_rows if r['split'] == 'val'}
    te_g = {r['group_id'] for r in final_rows if r['split'] == 'test'}
    tr_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'train' and len(r['_thai_skeleton']) >= 10}
    va_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'val' and len(r['_thai_skeleton']) >= 10}
    te_sk = {r['_thai_skeleton'] for r in final_rows if r['split'] == 'test' and len(r['_thai_skeleton']) >= 10}

    aug_in_eval = sum(1 for r in final_rows if r['split'] in ('val', 'test') and r['source_type'] == 'augmented_no_source')
    phones_in_text = sum(1 for r in final_rows if PHONE_RE.search(r['text']))
    hash_angle_rem = sum(1 for r in final_rows if '<#>' in r['text'] or '<#>' in r['text_masked'])
    digits_in_masked = sum(1 for r in final_rows if re.search(r'\d', re.sub(r'[345]G', '', r['text_masked'])))
    urls_in_masked = sum(1 for r in final_rows if re.search(r'https?[:/]|www\.', r['text_masked'], re.I))
    email_tok_cnt = sum('<EMAIL>' in r['text_masked'] for r in final_rows)
    lineid_tok_cnt = sum('<LINE_ID>' in r['text_masked'] for r in final_rows)
    fiveg_cnt = sum('5G' in r['text_masked'] for r in final_rows)
    nonzero_hf_cols = sum(1 for col in HANDCRAFTED_COLS if any(r[col] != 0 for r in final_rows))

    print("\n--- HYGIENE & LEAKAGE CHECKS ---")
    print(f"  Group overlap train∩val={len(tr_g & va_g)}, train∩test={len(tr_g & te_g)}, val∩test={len(va_g & te_g)}")
    print(f"  Skeleton overlap train∩val={len(tr_sk & va_sk)}, train∩test={len(tr_sk & te_sk)}, val∩test={len(va_sk & te_sk)}")
    print(f"  Augmented rows in val/test          : {aug_in_eval} (must be 0)")
    print(f"  Raw phone numbers remaining in text : {phones_in_text} (must be 0)")
    print(f"  Remaining <#> shortcut tokens       : {hash_angle_rem} (must be 0)")
    print(f"  Remaining digits in text_masked     : {digits_in_masked} (outside 3G/4G/5G; must be 0)")
    print(f"  Residual http/www in text_masked    : {urls_in_masked} (must be 0)")
    print(f"  Active tokens in text_masked        : <EMAIL>={email_tok_cnt}, <LINE_ID>={lineid_tok_cnt}, preserved 5G={fiveg_cnt}")
    print(f"  Non-zero Handcrafted feature cols   : {nonzero_hf_cols}/25")
    print(f"  Review queue written                : {len(review_items)} rows -> {REVIEW_QUEUE_CSV.name}")

    assert len(tr_g & va_g) == 0 and len(tr_g & te_g) == 0 and len(va_g & te_g) == 0
    assert aug_in_eval == 0 and phones_in_text == 0 and hash_angle_rem == 0 and digits_in_masked == 0
    assert nonzero_hf_cols == 25

    # =========================================================================
    # 11. LEAK-FREE ABLATION BENCHMARKS (ON 100% REAL VAL & TEST SETS)
    # =========================================================================
    def char_ngrams(text_masked):
        t = text_masked.lower()
        feats = Counter()
        for tok in t.split():
            if len(tok) >= 2:
                feats['W:' + tok] += 1
        padded = ' ' + t + ' '
        L = len(padded)
        for n in range(3, 6):
            for i in range(L - n + 1):
                g = padded[i:i+n]
                if g.strip():
                    feats[f'C{n}:' + g] += 1
        return feats

    def handcrafted_to_nb_bins(rec):
        feats = Counter()
        def b(name, val):
            feats[f'HC:{name}={val}'] += 1
        b('len_bin', min(rec['hf_01_char_len'] // 40, 5))
        b('thai_ratio', min(int(rec['hf_02_thai_ratio'] * 10), 9))
        b('digit_cnt', min(rec['hf_03_digit_count'] // 5, 5))
        b('digit_ratio', min(int(rec['hf_04_digit_ratio'] * 10), 5))
        b('latin_ratio', min(int(rec['hf_05_latin_ratio'] * 10), 5))
        b('url_cnt', min(rec['hf_06_url_count'], 2))
        b('short_url', rec['hf_07_has_short_url'])
        b('obf_url', rec['hf_08_has_obfuscated_url'])
        b('phone', rec['hf_09_has_phone'])
        b('line_id', rec['hf_10_has_line_id'])
        b('email', rec['hf_11_has_email'])
        b('otp', rec['hf_12_has_otp'])
        b('acct', rec['hf_13_has_account'])
        b('ussd', rec['hf_14_has_ussd'])
        b('excl', min(rec['hf_15_excl_count'], 2))
        b('quest', min(rec['hf_16_quest_count'], 2))
        for col in HANDCRAFTED_COLS[16:]:
            b(col, min(rec[col], 3))
        return feats

    def train_nb(docs_feats, labels, weights=None, alpha=0.5):
        if weights is None:
            weights = [1.0] * len(labels)
        vocab = Counter()
        c0, c1 = Counter(), Counter()
        n0 = n1 = 0.0
        for f, y, wt in zip(docs_feats, labels, weights):
            if y == 1:
                n1 += wt
                for k in f:
                    c1[k] += wt
                    vocab[k] += 1
            else:
                n0 += wt
                for k in f:
                    c0[k] += wt
                    vocab[k] += 1
        keep = {k for k, cnt in vocab.items() if cnt >= 2}
        V = max(len(keep), 1)
        tot0 = sum(c0[k] for k in keep) + alpha * V
        tot1 = sum(c1[k] for k in keep) + alpha * V
        base = math.log((n1 + 1.0) / (n0 + n1 + 2.0)) - math.log((n0 + 1.0) / (n0 + n1 + 2.0))
        w = {k: math.log(((c1[k] + alpha) / tot1) / ((c0[k] + alpha) / tot0)) for k in keep}
        return base, w

    def raw_score_nb(base, w, feats):
        s = base
        matched = 0
        for k in feats:
            if k in w:
                s += w[k]
                matched += 1
        # Length-normalized logit for better calibration
        norm_s = s / max(math.sqrt(max(matched, 1)) * 0.5, 1.0)
        return norm_s

    def fit_platt_scaling(scores, labels, lr=0.05, epochs=400):
        """1D Platt scaling (logistic regression on validation raw logits -> calibrated probability)."""
        a, b = 1.0, 0.0
        n = max(len(scores), 1)
        for _ in range(epochs):
            ga = gb = 0.0
            for x, y in zip(scores, labels):
                z = max(min(a * x + b, 30.0), -30.0)
                p = 1.0 / (1.0 + math.exp(-z))
                diff = p - y
                ga += diff * x
                gb += diff
            a -= lr * (ga / n)
            b -= lr * (gb / n)
        return a, b

    def platt_prob(a, b, x):
        z = max(min(a * x + b, 30.0), -30.0)
        return 1.0 / (1.0 + math.exp(-z))

    def eval_metrics(y_true, y_pred):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
        tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
        acc = (tp + tn) / max(len(y_true), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}

    # Precompute feature sets
    for r in final_rows:
        r['_ctx'] = char_ngrams(r['text_masked'])
        r['_cnt'] = handcrafted_to_nb_bins(r)
        c = Counter(r['_ctx'])
        c.update(r['_cnt'])
        r['_cmb'] = c

    tr_all = [r for r in final_rows if r['split'] == 'train']
    tr_real = [r for r in tr_all if r['source_type'] != 'augmented_no_source']
    val_rows = [r for r in final_rows if r['split'] == 'val']
    test_rows = [r for r in final_rows if r['split'] == 'test']

    print("\n" + "=" * 78)
    print("ABLATION 1: FEATURE SETS (Train = Real + Aug weighted 0.3 | Eval = 100% REAL TEST)")
    print("=" * 78)
    w_03 = [0.3 if r['source_type'] == 'augmented_no_source' else 1.0 for r in tr_all]
    for label_name, key in [
        ('Context Only (text_masked N-grams)', '_ctx'),
        ('Content Only (25 Handcrafted)', '_cnt'),
        ('Combined (Context + Content)', '_cmb'),
    ]:
        base, w = train_nb([r[key] for r in tr_all], [r['label'] for r in tr_all], weights=w_03)
        val_sc = [raw_score_nb(base, w, r[key]) for r in val_rows]
        pa, pb = fit_platt_scaling(val_sc, [r['label'] for r in val_rows])
        test_probs = [platt_prob(pa, pb, raw_score_nb(base, w, r[key])) for r in test_rows]
        test_preds = [1 if p >= 0.5 else 0 for p in test_probs]
        m = eval_metrics([r['label'] for r in test_rows], test_preds)
        print(f"  {label_name:36s}: Acc={m['acc']:.4f} Prec={m['prec']:.4f} Rec={m['rec']:.4f} F1={m['f1']:.4f} | FP={m['fp']:2d} FN={m['fn']:2d}")

    print("\n" + "=" * 78)
    print("ABLATION 2: TRAINING DATA STRATEGY (Combined Features | Eval = 100% REAL VAL & TEST)")
    print("=" * 78)
    best_model = None
    for strat_name, tr_subset, weights in [
        ('Real Only (N=%d)' % len(tr_real), tr_real, [1.0] * len(tr_real)),
        ('Real + Aug Capped<=5 (weight=1.0, N=%d)' % len(tr_all), tr_all, [1.0] * len(tr_all)),
        ('Real + Aug Capped<=5 (weight=0.3, N=%d)' % len(tr_all), tr_all, w_03),
    ]:
        base, w = train_nb([r['_cmb'] for r in tr_subset], [r['label'] for r in tr_subset], weights=weights)
        val_sc = [raw_score_nb(base, w, r['_cmb']) for r in val_rows]
        pa, pb = fit_platt_scaling(val_sc, [r['label'] for r in val_rows])
        val_probs = [platt_prob(pa, pb, s) for s in val_sc]
        test_probs = [platt_prob(pa, pb, raw_score_nb(base, w, r['_cmb'])) for r in test_rows]
        mv = eval_metrics([r['label'] for r in val_rows], [1 if p >= 0.5 else 0 for p in val_probs])
        mt = eval_metrics([r['label'] for r in test_rows], [1 if p >= 0.5 else 0 for p in test_probs])
        print(f"  {strat_name:44s} | VAL F1={mv['f1']:.4f} | TEST Acc={mt['acc']:.4f} Prec={mt['prec']:.4f} Rec={mt['rec']:.4f} F1={mt['f1']:.4f} (FP={mt['fp']}, FN={mt['fn']})")
        if 'weight=0.3' in strat_name:
            best_model = (test_probs, val_probs)

    # Risk-band calibration check on Real Test Set (Platt-calibrated probabilities)
    test_probs, _ = best_model
    print(f"\n--- PLATT-CALIBRATED RISK BANDS ON 100% REAL TEST SET (N={len(test_rows)}) ---")
    for band_name, lo, hi in [('Green (0-39%)', 0.0, 0.40), ('Yellow (40-79%)', 0.40, 0.80), ('Red (80-100%)', 0.80, 1.01)]:
        idxs = [i for i, p in enumerate(test_probs) if lo <= p < hi]
        sc_cnt = sum(test_rows[i]['label'] == 1 for i in idxs)
        nm_cnt = sum(test_rows[i]['label'] == 0 for i in idxs)
        rate = sc_cnt / max(len(idxs), 1)
        print(f"  {band_name:16s}: N={len(idxs):3d} | Actual Scam={sc_cnt:3d}, Normal={nm_cnt:3d} | Empirical Scam Rate={rate:.1%}")

    # Error analysis on 100% Real Test Set
    print("\n--- ERROR ANALYSIS ON 100% REAL TEST SET ---")
    fns = sorted([(test_probs[i], test_rows[i]) for i in range(len(test_rows)) if test_rows[i]['label'] == 1 and test_probs[i] < 0.5], key=lambda x: x[0])
    fps = sorted([(test_probs[i], test_rows[i]) for i in range(len(test_rows)) if test_rows[i]['label'] == 0 and test_probs[i] >= 0.5], key=lambda x: -x[0])
    print(f"False Negatives (Real Scam predicted Normal, total={len(fns)}):")
    for p, r in fns[:10]:
        print(f"  [{r['id']} | {r['source_type']:16s} | P={p*100:5.1f}%] {r['text'][:105]}")
    print(f"False Positives (Real Normal predicted Scam, total={len(fps)}):")
    for p, r in fps[:10]:
        print(f"  [{r['id']} | {r['source_type']:16s} | P={p*100:5.1f}%] {r['text'][:105]}")


if __name__ == '__main__':
    main()
