r"""
Compute Cohen's Kappa (Inter-Annotator Agreement) from dataset/review_queue.csv.

Usage:
  1. Annotator 2 fills `annotator2_label` (0 = normal, 1 = scam) in `dataset/review_queue.csv`.
  2. Run: python -X utf8 .\dataset\compute_kappa.py
"""

import csv
from collections import Counter
from pathlib import Path

REVIEW_CSV = Path(__file__).resolve().parent.parent / "ver3" / "review_queue_v3.csv"


def cohens_kappa(y1, y2):
    n = len(y1)
    if n == 0:
        return None
    agree = sum(a == b for a, b in zip(y1, y2))
    po = agree / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in (0, 1))
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    return po, pe, kappa, agree, n


def main():
    with open(REVIEW_CSV, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))

    done = []
    for r in rows:
        v2 = r.get('annotator2_label', '').strip()
        if v2 in ('0', '1'):
            done.append((r, int(r['current_label']), int(v2)))

    print(f"Review queue total rows : {len(rows)}")
    print(f"Annotated by Annotator 2: {len(done)}")
    if not done:
        print("\nNo rows have `annotator2_label` filled yet (expected 0 or 1).")
        print("Tip: Hide `current_label` and `current_label_name` columns in Excel for blind review.")
        return

    y1 = [a for _, a, _ in done]
    y2 = [b for _, _, b in done]
    po, pe, k, agree, n = cohens_kappa(y1, y2)
    print(f"\nOverall Agreement (Po)  : {po:.4f} ({agree}/{n})")
    print(f"Expected Agreement (Pe) : {pe:.4f}")
    print(f"Cohen's Kappa           : {k:.4f}")

    # Breakdown by review_reason
    print("\nBreakdown by review_reason:")
    reasons = sorted(set(r['review_reason'] for r, _, _ in done))
    for reason in reasons:
        sub = [(a, b) for r, a, b in done if r['review_reason'] == reason]
        r_po, _, r_k, r_ag, r_n = cohens_kappa([a for a, _ in sub], [b for _, b in sub])
        print(f"  {reason:24s}: N={r_n:3d} | Po={r_po:.4f} ({r_ag}/{r_n}) | kappa={r_k:.4f}")

    disagreements = [(r, a, b) for r, a, b in done if a != b]
    print(f"\nDisagreements ({len(disagreements)} rows):")
    for r, a, b in disagreements:
        print(f"  [{r['id']} | {r['review_reason']} | cur={a} vs ann2={b}] {r['text'][:95]} | note={r.get('annotator2_notes','')}")


if __name__ == '__main__':
    main()
