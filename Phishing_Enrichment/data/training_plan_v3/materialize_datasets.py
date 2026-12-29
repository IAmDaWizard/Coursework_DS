"""Materialize six tabular training variants per fold. Never trains a model."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({c:r[c] for c in fields} for r in rows)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.project.resolve()
    data = root/'data'
    plan_path = data/'training_plan_v3/plan.json'
    plan = json.loads(plan_path.read_text())
    for name, expected in plan['sha256'].items():
        if sha(root/name) != expected:
            raise ValueError(f'Input changed: {name}')
    out = data/'training_plan_v3/datasets'
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    fields = plan['features'] + ['Result']
    cols = plan['features']
    key = lambda row: tuple(row[c] for c in cols)
    out.mkdir()
    all_folds = []
    for i in range(1, 6):
        fold = data/f'training_ready_v2/fold_{i}'
        manual_path = data/f'enrichment_train_only_v2/fold_{i}/manual_reconstructed.csv'
        base, val, small, full, manual = (read(p) for p in (
            fold/'train.csv', fold/'validation.csv', fold/'synthetic_small.csv',
            fold/'synthetic.csv', manual_path))
        dest = out/f'fold_{i}'
        dest.mkdir()
        write_csv(dest/'validation.csv', fields, val)
        val_keys = {key(r) for r in val}
        variants = ([('original', base)], [('original', base), ('manual_reconstruction', manual)],
                    [('original', base), ('synthetic_small', small)],
                    [('original', base), ('manual_reconstruction', manual), ('synthetic_small', small)],
                    [('original', base), ('synthetic_full', full)],
                    [('original', base), ('manual_reconstruction', manual), ('synthetic_full', full)])
        reports = []
        for n, parts in enumerate(variants, 1):
            rows = [r for _, part in parts for r in part]
            assert all(r['Result'] in ('-1', '1') for r in rows)
            keys = {key(r) for r in rows}
            if keys & val_keys:
                raise ValueError(f'Fold {i}, variant {n}: overlap with validation')
            filename = f'experiment_{n}_train.csv'
            write_csv(dest/filename, fields, rows)
            offset = 2; segments = []
            for name, part in parts:
                segments.append(dict(source=name, first_csv_line=offset, rows=len(part)))
                offset += len(part)
            reports.append(dict(experiment=n, file=filename, rows=len(rows), unique_vectors=len(keys),
                                class_counts=dict(Counter(r['Result'] for r in rows)),
                                segments=segments, sha256=sha(dest/filename)))
        report = dict(fold=i, validation_rows=len(val), validation_sha256=sha(dest/'validation.csv'),
                      experiments=reports)
        write_json(dest/'manifest.json', report)
        all_folds.append(report)
    write_json(out/'manifest.json', dict(plan_sha256=sha(plan_path), folds=all_folds,
               limitations=plan['limitations'], training_executed=False))
    print(f'Prepared 30 training CSV and 5 validation CSV: {out}')


if __name__ == '__main__':
    main()
