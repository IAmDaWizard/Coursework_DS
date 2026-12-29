import os
from pathlib import Path
import csv, json, random, hashlib
from collections import defaultdict, Counter

BASE = Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2]))
SEED = 42

def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(p, rows):
    with p.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def make(src, out, group, key, label, note):
    dev = read(src/'train.csv') + read(src/'val.csv')
    test = read(src/'test.csv')
    groups = defaultdict(list)
    for r in dev:
        groups[group(r)].append(r)
    assert not set(groups) & {group(r) for r in test}, 'Test leakage'
    assert len({key(r) for r in dev+test}) == len(dev)+len(test) or note == 'phishing', 'Duplicate IDs'
    totals = Counter(label(r) for r in dev)
    rng = random.Random(SEED)
    items = list(groups.items())
    rng.shuffle(items)
    items.sort(key=lambda x: -len(x[1]))
    counts = [Counter() for _ in range(5)]
    sizes = [0]*5
    assign = {}
    for g, rows in items:
        c = Counter(label(r) for r in rows)
        def cost(i):
            delta = sum(((counts[i][k]+c[k]-totals[k]/5)**2 -
                         (counts[i][k]-totals[k]/5)**2)/totals[k] for k in totals)
            return delta, sizes[i], i
        i = min(range(5), key=cost)
        assign[g] = i+1
        counts[i].update(c)
        sizes[i] += len(rows)
    out.mkdir(exist_ok=False)
    manifest = [dict(r, cv_fold=assign[group(r)]) for r in dev]
    write(out/'development_folds.csv', manifest)
    write(out/'heldout_test.csv', test)
    for i in range(1,6):
        write(out/f'fold_{i}_validation.csv', [r for r in manifest if r['cv_fold']==i])
        write(out/f'fold_{i}_train.csv', [r for r in manifest if r['cv_fold']!=i])
    assert sum(sizes)==len(dev) and all(sizes)
    report = dict(seed=SEED, folds=5, development=len(dev), heldout_test=len(test),
        group_unit=note, fold_sizes=sizes,
        fold_classes=[dict(c) for c in counts],
        cross_fold_group_overlap=0, test_group_overlap=0,
        enrichment='Not included. Resolve provenance and train-only generation per fold before augmented experiments.',
        strategy='Seeded largest-first greedy class balancing; existing test excluded.',
        manifest_sha256=hashlib.sha256((out/'development_folds.csv').read_bytes()).hexdigest())
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(note, json.dumps(report,ensure_ascii=False))

def main():
    tab = BASE/'Phishing_Enrichment/data'
    src = tab/'splits_60_20_20'
    # All feature columns define the group, excluding Result.
    make(src,tab/'cv5_grouped', lambda r: tuple(v for k,v in r.items() if k!='Result'),
         lambda r: tuple(r.values()), lambda r:r['Result'], 'phishing')
    aud = BASE/'Voice/data'
    make(aud/'splits_speaker_60_20_20',aud/'cv5_speaker',
         lambda r:r['actor'],lambda r:r['file_name'],lambda r:r['emotion_code'],'speaker')

if __name__ == '__main__':
    main()
