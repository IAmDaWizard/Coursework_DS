"""Audit nominal ARFF and split feature-identical groups; standard library only."""
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data/splits_60_20_20'
SEED = 42


def read_arff(path):
    columns, domains, rows = [], [], []
    in_data = False
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('%'):
            continue
        if line.lower() == '@data':
            in_data = True
        elif in_data:
            row = tuple(int(x.strip()) for x in line.split(','))
            assert len(row) == len(columns), 'Invalid row width'
            assert all(x in d for x, d in zip(row, domains)), 'Invalid/missing value'
            rows.append(row)
        elif line.lower().startswith('@attribute'):
            m = re.fullmatch(r'@attribute\s+(\S+)\s+\{(.*?)\}', line, re.I)
            assert m, line
            columns.append(m[1])
            domains.append(set(map(int, m[2].split(','))))
    assert len(columns) == 31 and columns[-1] == 'Result'
    return columns, domains, rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_id(row):
    return hashlib.sha256(','.join(map(str, row[:-1])).encode()).hexdigest()


def audit(rows):
    labels = defaultdict(set)
    for r in rows:
        labels[r[:-1]].add(r[-1])
    conflict = {x for x, y in labels.items() if len(y) > 1}
    return dict(rows=len(rows), classes=dict(Counter(r[-1] for r in rows)),
                missing_or_invalid_values=0, unique_full_rows=len(set(rows)),
                duplicate_full_rows_excess=len(rows)-len(set(rows)),
                unique_feature_groups=len(labels), conflicting_feature_groups=len(conflict),
                rows_in_conflicting_groups=sum(r[:-1] in conflict for r in rows))


def write_csv(name, columns, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def main():
    original = ROOT / 'data/original/Training Dataset.arff'
    enriched = ROOT / 'data/enriched/Training Dataset Enriched PhishTank.arff'
    inputs = [original, enriched, ROOT / 'data/enriched/Enrichment Instances.xlsx']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    columns, domains, rows = read_arff(original)
    ec, ed, combined = read_arff(enriched)
    assert columns == ec and domains == ed
    assert combined[:len(rows)] == rows, 'Original rows are not an unchanged prefix'
    extra = combined[len(rows):]
    assert len(extra) == 100
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r[:-1]].append(i)
    # Integer per-class targets; total 6633 / 2211 / 2211.
    targets = [[2939, 3694], [980, 1231], [979, 1232]]
    counts = [[0, 0] for _ in range(3)]
    names = ['train', 'val', 'test']
    rng = random.Random(SEED)
    items = list(groups.items())
    rng.shuffle(items)
    items.sort(key=lambda item: -len(item[1]))
    assignment = {}
    for features, ids in items:
        n = [sum(rows[i][-1] == label for i in ids) for label in (-1, 1)]
        # Minimize the incremental squared distance to per-class targets.
        def cost(s):
            return sum(((counts[s][c]+n[c]-targets[s][c])**2 -
                        (counts[s][c]-targets[s][c])**2)/targets[s][c] for c in range(2))
        s = min(range(3), key=cost)
        assignment[features] = s
        counts[s] = [counts[s][c]+n[c] for c in range(2)]
    split_ids = [[i for i, r in enumerate(rows) if assignment[r[:-1]] == s] for s in range(3)]
    group_sets = [{rows[i][:-1] for i in ids} for ids in split_ids]
    assert all(not group_sets[a] & group_sets[b] for a, b in ((0, 1), (0, 2), (1, 2)))
    assert sorted(i for ids in split_ids for i in ids) == list(range(len(rows)))
    # Do not overwrite an earlier split/run.
    OUT.mkdir(exist_ok=False)
    for name, ids in zip(names, split_ids):
        write_csv(name+'.csv', columns, (rows[i] for i in ids))
    write_csv('split_manifest.csv', ['row_id', 'source_row_1based', 'split', 'feature_group_sha256', 'Result'],
              ((f'original_{i+1:05d}', i+1, names[assignment[r[:-1]]], group_id(r), r[-1]) for i, r in enumerate(rows)))
    conflicts = {x for x, ids in groups.items() if len({rows[i][-1] for i in ids}) > 1}
    write_csv('conflicting_labels.csv', ['row_id', 'split', 'feature_group_sha256']+columns,
              ((f'original_{i+1:05d}', names[assignment[r[:-1]]], group_id(r), *r)
               for i, r in enumerate(rows) if r[:-1] in conflicts))
    write_csv('enrichment_pending_review.csv', columns, extra)
    matches = Counter()
    extra_manifest = []
    for i, r in enumerate(extra):
        matched = names[assignment[r[:-1]]] if r[:-1] in assignment else 'none'
        matches[matched] += 1
        extra_manifest.append((f'enriched_{i+1:03d}', len(rows)+i+1, group_id(r), matched,
                               'pending_donor_provenance_review', r[-1]))
    write_csv('enrichment_audit.csv', ['row_id', 'combined_row_1based', 'feature_group_sha256',
                                      'exact_feature_match_split', 'status', 'Result'], extra_manifest)
    report = dict(seed=SEED, strategy='seeded largest-first feature-group allocation to stratified 60/20/20 targets',
                  source_sha256=hashes, original=audit(rows), enriched_combined=audit(combined),
                  enrichment_only=audit(extra), original_unchanged_prefix=True,
                  enrichment_feature_matches=dict(matches), splits={name:audit([rows[i] for i in ids])
                  for name, ids in zip(names, split_ids)}, cross_split_feature_overlap=0,
                  enrichment_status='All 100 withheld: same-class imputation used full original data; donor IDs unavailable.')
    for p in inputs:
        assert sha(p) == hashes[str(p.relative_to(ROOT))], 'Input modified'
    for name, ids in zip(names, split_ids):
        with (OUT/(name+'.csv')).open() as f:
            reader = csv.reader(f)
            assert next(reader) == columns
            assert [tuple(map(int, r)) for r in reader] == [rows[i] for i in ids]
    report['output_sha256'] = {p.name:sha(p) for p in sorted(OUT.glob('*.csv'))}
    (OUT/'audit_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    text = ['# Проверка и разбиение Phishing Websites', '',
            'Исходные ARFF и XLSX не изменены. SHA-256 сохранены в audit_report.json.',
            'В CSV только исходные 30 признаков и Result; идентификаторы вынесены в split_manifest.csv.',
            '', '| Часть | Строк | Фишинг -1 | Легитимные 1 |', '|---|---:|---:|---:|']
    for name in names:
        a = report['splits'][name]
        text.append(f"| {name} | {a['rows']} | {a['classes'].get(-1,0)} | {a['classes'].get(1,0)} |")
    a = report['original']
    text += ['', f"Полные дубликаты сверх первого: {a['duplicate_full_rows_excess']}. "
             f"Группы одинаковых признаков с разными метками: {a['conflicting_feature_groups']} "
             f"({a['rows_in_conflicting_groups']} строк).",
             'Строки не удалены, метки не исправлены: все варианты одной группы находятся в одной части. '
             'Конфликты перечислены в conflicting_labels.csv; это неоднозначность признаков, не доказанная ошибка метки.',
             'Пересечение наборов признаков между частями: 0. Пропуски и недопустимые категории: 0.',
             '', '## Ограничения и обогащение',
             '100 добавленных строк сохранены отдельно в enrichment_pending_review.csv и пока НЕ включены в train.',
             'README описывает импутацию по ближайшей строке того же класса из всего исходного набора. '
             'Без идентификаторов доноров и маски импутированных ячеек нельзя исключить влияние val/test. '
             'Отсутствие точных совпадений не доказывает отсутствие утечки. Требуется восстановить происхождение '
             'или пересчитать обогащение с донорской базой только из train.',
             'Сопоставления точных наборов признаков обогащения указаны в enrichment_audit.csv.',
             'В исходном ARFF нет URL/доменов: исключены только точные пересечения признаков, '
             'независимость по сайтам/доменам подтвердить невозможно.',
             '', '## Использование',
             'Генератор обучать только на train.csv. Синтетику добавлять только к train. '
             'val.csv использовать для выбора параметров; test.csv — только для финальной оценки.',
             'Никакая нормализация, импутация или синтетическая генерация на этом этапе не выполнялась.',
             'Для оценки на повторяющихся строках дополнительно полезны метрики с равным весом групп.',
             '', '## Воспроизводимость',
             'Python 3, только стандартная библиотека. Из корня проекта: `python3 prepare_splits.py`.',
             'Seed = 42. При существующей выходной папке скрипт прекращает работу, не перезаписывая разбиение.']
    (OUT/'README.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
