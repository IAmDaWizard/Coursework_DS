"""Prepare/audit or train six CatBoost variants using train-only enrichment.

Run --prepare first. Existing v2 synthetic data has a documented test-aware
selection limitation; this script does not claim an untouched final test.
"""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

SETTINGS = dict(iterations=300, depth=6, learning_rate=.05, loss_function='Logloss',
                thread_count=4, verbose=False, allow_writing_files=False)
NAMES = ['original', 'reconstructed_enrichment', 'small_synthetic',
         'enrichment_and_small', 'full_synthetic', 'enrichment_and_full']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def dump(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def inspect(root):
    data = root/'data'
    base = data/'training_ready_v2'
    manual_base = data/'enrichment_train_only_v2'
    proto = json.loads((base/'protocol.json').read_text())
    mp = json.loads((manual_base/'protocol.json').read_text())
    cols = proto['features']
    assert cols == mp['features'] and 'Statistical_report' not in cols
    raw_path = data/'splits_60_20_20/enrichment_pending_review.csv'
    assert sha(raw_path) == mp['input_sha256']
    raw = read(raw_path)
    files = [base/'protocol.json', manual_base/'protocol.json', raw_path]
    folds = []
    key = lambda r: tuple(r[c] for c in cols)
    for i in range(1, 6):
        fold = base/f'fold_{i}'
        rec = manual_base/f'fold_{i}'
        train_p, val_p = fold/'train.csv', fold/'validation.csv'
        syn_p, small_p = fold/'synthetic.csv', fold/'synthetic_small.csv'
        manual_p, donor_p = rec/'manual_reconstructed.csv', rec/'donor_manifest.csv'
        ready_p, audit_p = fold/'ready.json', rec/'audit.json'
        ready, audit = json.loads(ready_p.read_text()), json.loads(audit_p.read_text())
        assert all(sha(fold/n) == h for n,h in ready['sha256'].items())
        assert all(sha(rec/n) == h for n,h in audit['sha256'].items())
        assert sha(train_p) == audit['train_sha256']
        train, val, syn, small, manual, manifest = map(read,
            (train_p, val_p, syn_p, small_p, manual_p, donor_p))
        assert len(raw) == len(manual) == len(manifest) == 100
        observed = set(mp['retained_fields'])
        for r, m, orig in zip(manual, manifest, raw):
            donor = train[int(m['donor_train_csv_line'])-2]
            assert r['Result'] == donor['Result'] == orig['Result']
            assert all(r[c] == (orig[c] if c in observed else donor[c]) for c in cols)
        tk, vk, sk, mk = ({key(r) for r in rows} for rows in (train, val, syn, manual))
        assert not tk & vk and not sk & tk and not sk & vk and not mk & vk
        assert not mk & sk
        assert len(syn) == len(sk) == 11055 and len(small) == 100
        assert {(key(r), r['Result']) for r in small} <= {(key(r), r['Result']) for r in syn}
        files.extend((train_p,val_p,syn_p,small_p,manual_p,donor_p,ready_p,audit_p))
        folds.append(dict(fold=i, train=len(train), validation=len(val), manual=len(manual),
                          unique_manual=len(mk), synthetic=len(syn), small=len(small),
                          manual_train_overlap=len(mk & tk)))
    return dict(features=cols, settings=SETTINGS, variants=NAMES, folds=folds,
                sha256={str(p.relative_to(root)):sha(p) for p in files},
                limitations=['Manual data is approximate reconstruction, not original measurements; '
                             'same-class train donors, repeated vectors retained.',
                             'Existing synthetic selection and fold construction used held-out feature '
                             'vectors to remove collisions. Test is not fully untouched.',
                             'Statistical_report excluded as target-derived.'])


def train(root, plan):
    import pandas as pd
    from catboost import CatBoostClassifier
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, log_loss, roc_curve

    cols = plan['features']
    out = root/'data/training_plan_v3/results'
    out.mkdir(exist_ok=True)
    config = out/'settings.json'
    if config.exists():
        assert json.loads(config.read_text()) == plan, 'Results belong to another plan'
    else:
        dump(config, plan)
    results = []
    for i in range(1, 6):
        fold = root/f'data/training_ready_v2/fold_{i}'
        rec = root/f'data/enrichment_train_only_v2/fold_{i}'
        base, val, small, full, manual = (pd.read_csv(p) for p in (
            fold/'train.csv', fold/'validation.csv', fold/'synthetic_small.csv',
            fold/'synthetic.csv', rec/'manual_reconstructed.csv'))
        vx, vy = val[cols].astype(str), (val.Result == -1).astype(int)
        for variant, parts in enumerate(([base], [base,manual], [base,small],
                                         [base,manual,small], [base,full], [base,manual,full]), 1):
            dest = out/f'fold_{i}_experiment_{variant}'
            dest.mkdir(exist_ok=True)
            metric = dest/'metrics.json'
            if metric.exists():
                results.append(json.loads(metric.read_text())); continue
            frame = pd.concat(parts, ignore_index=True)
            model = CatBoostClassifier(**SETTINGS, random_seed=42+i)
            start = time.perf_counter()
            model.fit(frame[cols].astype(str), (frame.Result == -1).astype(int),
                      cat_features=cols, eval_set=(vx,vy), use_best_model=False)
            seconds = time.perf_counter()-start
            prob = model.predict_proba(vx)[:,1]; pred = (prob >= .5).astype(int)
            result = dict(fold=i, experiment=variant, name=NAMES[variant-1], train=len(frame),
                          validation=len(val), seconds=seconds, seed=42+i,
                          accuracy=accuracy_score(vy,pred), f1=f1_score(vy,pred),
                          precision=precision_score(vy,pred,zero_division=0),
                          recall=recall_score(vy,pred,zero_division=0),
                          roc_auc=roc_auc_score(vy,prob), log_loss=log_loss(vy,prob))
            model.save_model(str(dest/'model.cbm'))
            pd.DataFrame(model.get_evals_result()['validation']).to_csv(dest/'history.csv', index=False)
            fpr, tpr, thresholds = roc_curve(vy, prob)
            pd.DataFrame(dict(fpr=fpr, tpr=tpr, threshold=thresholds)).to_csv(dest/'roc.csv', index=False)
            pd.DataFrame(dict(target=vy.to_numpy(), probability=prob)).to_csv(dest/'validation_predictions.csv', index=False)
            dump(metric, result); results.append(result)
            print(f'Fold {i}/5 variant {variant}/6 F1={result["f1"]:.4f}', flush=True)
    metrics = pd.DataFrame(results)
    metrics.to_csv(out/'metrics.csv', index=False)
    measures = ['accuracy','f1','precision','recall','roc_auc','log_loss','seconds']
    summary = metrics.groupby('experiment')[measures].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    for m in measures:
        summary[m+'_ci95_halfwidth'] = 2.776445105*summary[m+'_std']/math.sqrt(5)
    summary.to_csv(out/'cv_summary.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--prepare', action='store_true', help='Audit only; do not train')
    parser.add_argument('--train', action='store_true', help='Explicitly start classifier training')
    args = parser.parse_args()
    if args.prepare == args.train: parser.error('choose exactly one of --prepare or --train')
    root = args.project.resolve()
    plan = inspect(root)
    dest = root/'data/training_plan_v3'
    if args.prepare:
        dest.mkdir(exist_ok=True)
        p = dest/'plan.json'
        if p.exists() and json.loads(p.read_text()) != plan:
            raise ValueError('Existing plan differs; use a new output directory')
        dump(p, plan)
        print(json.dumps(plan['folds'], ensure_ascii=False, indent=2))
        print('Plan ready:', p, '(no classifiers trained)')
    else:
        if json.loads((dest/'plan.json').read_text()) != plan:
            raise ValueError('Inputs changed since preparation')
        SETTINGS['iterations'] = 486
        plan['settings'] = dict(SETTINGS)
        plan['training_script_sha256'] = sha(Path(__file__))
        train(root, plan)


if __name__ == '__main__':
    main()
