"""Reconstruct enrichment with donors restricted to each training partition.

This is not recovery of the original observation masks. See protocol.json.
No model fitting and no held-out data used to select donors.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

OBSERVED = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 18, 24, 25, 26, 28)
EXCLUDED = 'Statistical_report'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def reconstruct(folder, train_path, raw, full_cols, cols, version):
    folder.mkdir()
    _, train = read(train_path)
    donors = {label: [] for label in ('-1', '1')}
    for line, row in enumerate(train, 2):
        donors[row['Result']].append((line, row))
    observed_names = [full_cols[j] for j in OBSERVED]
    imputed_names = [c for c in cols if c not in observed_names]
    output, manifest = [], []
    used = {tuple(r[c] for c in cols) for r in train}
    for line, row in enumerate(raw, 2):
        label = row['Result']
        scored = [(sum(d[c] != row[c] for c in observed_names), n, d)
                  for n, d in donors[label]]
        distance = min(s[0] for s in scored)
        nearest = [s for s in scored if s[0] == distance]
        def tie_key(item):
            _, n, d = item
            key = tuple(row[c] if c in observed_names else d[c] for c in cols)
            return (key in used if version == 'v2' else False, n)
        _, donor_line, donor = min(nearest, key=tie_key)
        result = {c: row[c] if c in observed_names else donor[c] for c in cols}
        result['Result'] = label
        assert all(result[c] == donor[c] for c in imputed_names)
        assert all(result[c] == row[c] for c in observed_names)
        output.append(result)
        used.add(tuple(result[c] for c in cols))
        manifest.append(dict(manual_csv_line=line, donor_train_csv_line=donor_line,
                             label=label, observed_mismatches=distance,
                             retained_fields=';'.join(observed_names),
                             imputed_fields=';'.join(imputed_names)))
    write_csv(folder/'manual_reconstructed.csv', cols+['Result'], output)
    write_csv(folder/'donor_manifest.csv', list(manifest[0]), manifest)
    write_csv(folder/'train_with_manual.csv', cols+['Result'],
              [{c: r[c] for c in cols+['Result']} for r in train] + output)
    report = dict(train_rows=len(train), manual_rows=len(output),
                  manual_classes=dict(Counter(r['Result'] for r in output)),
                  unique_manual_vectors=len({tuple(r[c] for c in cols) for r in output}),
                  donor_rows_used=len({r['donor_train_csv_line'] for r in manifest}),
                  train_sha256=digest(train_path),
                  sha256={p.name: digest(p) for p in sorted(folder.iterdir())})
    write_json(folder/'audit.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--version', choices=('v1', 'v2'), default='v2')
    args = parser.parse_args()
    data = args.project.resolve()/'data'
    out = data/f'enrichment_train_only_{args.version}'
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    raw_path = data/'splits_60_20_20/enrichment_pending_review.csv'
    full_cols, raw = read(raw_path)
    assert len(raw) == 100 and full_cols[-1] == 'Result'
    cols = [c for c in full_cols if c not in (EXCLUDED, 'Result')]
    assert len(cols) == 29 and max(OBSERVED) < 29
    paths = {'fixed_60_20_20': data/'splits_60_20_20/train.csv'}
    paths.update({f'fold_{i}': data/f'training_ready_v2/fold_{i}/train.csv'
                  for i in range(1, 6)})
    for path in paths.values():
        header, rows = read(path)
        assert set(cols+['Result']) <= set(header)
        assert set(r['Result'] for r in rows) == {'-1', '1'}
    out.mkdir()
    reports = {name: reconstruct(out/name, path, raw, full_cols, cols, args.version)
               for name, path in paths.items()}
    protocol = dict(method='Nearest same-class donor by Hamming distance on retained fields; ' +
                    ('prefer unused vectors among equal-distance donors, then train CSV line' if args.version == 'v2' else 'ties by train CSV line'),
                    seed=None, input_sha256=digest(raw_path), features=cols,
                    retained_fields=[full_cols[j] for j in OBSERVED],
                    excluded=[EXCLUDED],
                    limitation='Original observation masks were not saved. Retained fields were assigned before imputation by the historical script, including proxy features. All other fields are recomputed, not recovered. Class-conditional imputation may introduce artifacts. Original URLs and donor provenance are not recovered.',
                    validation='Donors are exclusively rows of the named train.csv. No validation/test data used for donor choice. No models trained.',
                    partitions=reports)
    write_json(out/'protocol.json', protocol)
    print(json.dumps({n: {k: v[k] for k in ('train_rows', 'manual_rows', 'unique_manual_vectors')}
                      for n, v in reports.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
