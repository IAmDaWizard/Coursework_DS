"""Repeat the six CatBoost variants × five folds; isolate each fit for RSS.

Existing splits and generated datasets are reused, not regenerated. Evaluation
on the already inspected held-out test is descriptive, never used for tuning.
"""
import argparse
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, log_loss, roc_curve)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
OUT = DATA / 'catboost_seed44_v1'
OLD = DATA / 'training_plan_v3/results/settings.json'
SEED = 44
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'log_loss']
RATES = (0., .05, .10, .20)
NAMES = ['original', 'reconstructed_enrichment', 'small_synthetic',
         'enrichment_and_small', 'full_synthetic', 'enrichment_and_full']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + chr(10), encoding='utf-8')

def score(y, p):
    z = (p >= .5).astype(int)
    return dict(accuracy=accuracy_score(y,z), precision=precision_score(y,z,zero_division=0),
                recall=recall_score(y,z,zero_division=0), f1=f1_score(y,z,zero_division=0),
                roc_auc=roc_auc_score(y,p), log_loss=log_loss(y,p))

def settings():
    s = json.loads(OLD.read_text())
    return s['features'], dict(s['settings'], random_seed=SEED)

def inputs(fold, variant):
    base = DATA / f'training_ready_v2/fold_{fold}'
    rec = DATA / f'enrichment_train_only_v2/fold_{fold}'
    paths = [base / 'train.csv']
    if variant in (2,4,6): paths.append(rec / 'manual_reconstructed.csv')
    if variant in (3,4): paths.append(base / 'synthetic_small.csv')
    if variant in (5,6): paths.append(base / 'synthetic.csv')
    return paths, base / 'validation.csv'

def xy(frame, cols):
    return frame[cols].astype(str), (frame.Result == -1).astype(int)

def dest(fold, variant):
    return OUT / f'fold_{fold}_experiment_{variant}'

def worker(fold, variant):
    cols, config = settings(); folder = dest(fold, variant)
    if folder.exists(): raise FileExistsError(folder)
    paths, valpath = inputs(fold, variant)
    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    val = pd.read_csv(valpath); x,y = xy(frame, cols); vx,vy = xy(val, cols)
    model = CatBoostClassifier(**config)
    baseline_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    model.fit(x, y, cat_features=cols, eval_set=(vx,vy), use_best_model=False)
    seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 1 if sys.platform == 'darwin' else 1024
    p = model.predict_proba(vx)[:,1]
    result = dict(fold=fold, experiment=variant, name=NAMES[variant-1], seed=SEED,
                  train=len(frame), validation=len(val), seconds=seconds,
                  peak_rss_bytes=int(peak*unit), prefit_peak_rss_bytes=int(baseline_rss*unit),
                  **score(vy,p))
    folder.mkdir()
    model.save_model(str(folder / 'model.cbm'))
    dump(folder / 'validation_metrics.json', result)
    pd.DataFrame(model.get_evals_result()['validation']).to_csv(folder/'history.csv',index=False)
    fpr,tpr,threshold = roc_curve(vy,p)
    pd.DataFrame(dict(fpr=fpr,tpr=tpr,threshold=threshold)).to_csv(folder/'validation_roc.csv',index=False)
    pd.DataFrame(dict(target=vy.to_numpy(),probability=p)).to_csv(folder/'validation_predictions.csv',index=False)

def evaluate():
    cols,_ = settings()
    test = pd.read_csv(DATA/'training_ready_v2/heldout_test.csv'); tx,ty = xy(test,cols)
    test_rows, noise_rows, val_rows = [], [], []
    for fold in range(1,6):
        paths, vp = inputs(fold,1); base = pd.read_csv(paths[0]); val = pd.read_csv(vp)
        x,y = xy(val,cols); domains = {c:sorted(base[c].astype(str).unique()) for c in cols}
        models, clean = [], []
        for variant in range(1,7):
            folder = dest(fold,variant)
            val_rows.append(json.loads((folder/'validation_metrics.json').read_text()))
            model = CatBoostClassifier(); model.load_model(str(folder/'model.cbm')); models.append(model)
            p = model.predict_proba(tx)[:,1]
            test_rows.append(dict(fold=fold,experiment=variant,seed=SEED,**score(ty,p)))
            fpr,tpr,threshold = roc_curve(ty,p)
            pd.DataFrame(dict(fpr=fpr,tpr=tpr,threshold=threshold)).to_csv(folder/'test_roc.csv',index=False)
            clean.append(score(y,model.predict_proba(x)[:,1]))
            dump(folder/'test_metrics.json', test_rows[-1])
        # Same fixed RNG seed for each fold; three sequential paired draws.
        rng = np.random.default_rng(SEED)
        for rep in range(3):
            u = rng.random(x.shape); alt = rng.integers(0,2**31,size=x.shape)
            for rate in RATES[1:]:
                noisy = x.copy()
                for j,c in enumerate(cols):
                    orig = x[c].to_numpy(); arr = orig.copy()
                    for value in domains[c]:
                        other = [z for z in domains[c] if z != value]
                        if not other: continue
                        mask = (orig==value) & (u[:,j]<rate)
                        arr[mask] = np.asarray(other,dtype=object)[alt[mask,j]%len(other)]
                    noisy[c] = arr
                changed = float((noisy.to_numpy()!=x.to_numpy()).mean())
                for variant,model in enumerate(models,1):
                    s = score(y,model.predict_proba(noisy)[:,1])
                    noise_rows.append(dict(fold=fold,experiment=variant,rate=rate,repeat=rep+1,
                        changed_fraction=changed,f1_drop=clean[variant-1]['f1']-s['f1'],**s))
        for variant in range(1,7):
            noise_rows.append(dict(fold=fold,experiment=variant,rate=0.,repeat=0,
                                   changed_fraction=0.,f1_drop=0.,**clean[variant-1]))
    v,t,n = map(pd.DataFrame,(val_rows,test_rows,noise_rows))
    v.to_csv(OUT/'validation_metrics.csv',index=False); t.to_csv(OUT/'test_metrics.csv',index=False)
    n.to_csv(OUT/'validation_noise_metrics.csv',index=False)
    measures = METRICS + ['seconds','peak_rss_bytes']
    summary = v.groupby('experiment')[measures].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    for m in measures: summary[m+'_ci95_halfwidth'] = 2.776445105*summary[m+'_std']/math.sqrt(5)
    summary.to_csv(OUT/'validation_summary.csv')
    t.groupby('experiment')[METRICS].agg(['mean','std']).to_csv(OUT/'test_summary.csv')
    n.groupby(['experiment','rate','fold'])[METRICS+['f1_drop','changed_fraction']].mean().to_csv(OUT/'noise_fold_means.csv')

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--worker',nargs=2,type=int)
    args = parser.parse_args()
    if args.worker: return worker(*args.worker)
    if OUT.exists(): raise FileExistsError(OUT)
    old = json.loads(OLD.read_text())
    assert all(digest(ROOT/p)==h for p,h in old['sha256'].items()), 'Input hashes changed'
    cols,config = settings(); OUT.mkdir()
    dump(OUT/'protocol.json',dict(seed=SEED,settings=config,features=cols,
        input_plan_sha256=digest(OLD),script_sha256=digest(Path(__file__)),python=sys.version,
        platform=platform.platform(),noise_seed=SEED,noise_repeats=3,noise_rates=RATES,
        memory='Peak process RSS through fit, includes imports and data; separate process per fit.',
        test='Previously evaluated heldout; no tuning. Earlier feature-based collision filtering applies.',
        manual='Approximate reconstructed enrichment, not original measurements.'))
    for fold in range(1,6):
        for variant in range(1,7):
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(fold),str(variant)],check=True)
            print(f'Completed fold {fold}/5 variant {variant}/6',flush=True)
    evaluate(); print('All metrics saved:',OUT,flush=True)

if __name__ == '__main__': main()
