import os
"""Compute pre-adjudication pairwise agreement from recovered independent votes."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

DIR = (Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice/data/annotation_agreement')


def normalize(value):
    if not re.fullmatch(r'0[1-8]\|0[1-8]', value or ''):
        return None
    return tuple(sorted(value.split('|')))


def main():
    with (DIR / 'consensus_proposals.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 200:
        raise ValueError('Expected 200 rows')
    results = {}
    for a, b in [('dubchak', 'egor'), ('dubchak', 'dan'), ('egor', 'dan')]:
        pairs = [(normalize(r[a]), normalize(r[b])) for r in rows]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        n = len(pairs)
        if not n:
            raise ValueError('No valid pairs')
        ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
        matches = sum(x == y for x, y in pairs)
        observed = matches / n
        expected = sum(ca[k] * cb[k] for k in ca) / n**2
        results[a + '_' + b] = dict(valid=n, excluded=len(rows)-n, matches=matches,
            agreement_percent=100*observed, expected_agreement=expected,
            cohen_kappa=(observed-expected)/(1-expected) if expected < 1 else None)
    report = dict(unit='Exact unordered pair of emotion codes; repeats retained',
        source='Recovered votes before adjudication; missing/invalid excluded per pair',
        metrics=results, consensus_status=dict(Counter(r['status'] for r in rows)),
        note='agreement.json is an older source-reference comparison, not three human raters')
    with (DIR / 'agreement_three_annotators.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
