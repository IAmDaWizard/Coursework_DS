"""Locked-model validation corruption and clean held-out evaluation; no tuning."""
from pathlib import Path
import json, hashlib, subprocess, sys, resource, time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, log_loss, roc_curve

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT/'data'
MODELS = DATA/'training_plan_v3/results'
OUT = MODELS/'final_assessment_486'
RATES = (0., .05, .10, .20)

def score(y,p):
    z=(p>=.5).astype(int)
    return dict(f1=f1_score(y,z,zero_division=0), accuracy=accuracy_score(y,z), precision=precision_score(y,z,zero_division=0), recall=recall_score(y,z,zero_division=0), roc_auc=roc_auc_score(y,p), log_loss=log_loss(y,p))

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def memory_worker(v):
    plan=json.loads((MODELS/'settings.json').read_text()); cols=plan['features']
    fold=DATA/'training_ready_v2/fold_1'; rec=DATA/'enrichment_train_only_v2/fold_1'
    paths=[fold/'train.csv']
    if v in (2,4,6): paths.append(rec/'manual_reconstructed.csv')
    if v in (3,4): paths.append(fold/'synthetic_small.csv')
    if v in (5,6): paths.append(fold/'synthetic.csv')
    frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    settings=plan['settings'].copy(); settings['random_seed']=43
    model=CatBoostClassifier(**settings)
    start=time.perf_counter(); model.fit(frame[cols].astype(str),(frame.Result==-1).astype(int),cat_features=cols)
    print(json.dumps(dict(variant=v,fold=1,rows=len(frame),fit_seconds=time.perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))

def main():
    OUT.mkdir(exist_ok=False)
    plan=json.loads((MODELS/'settings.json').read_text()); cols=plan['features']
    config=dict(rates=RATES,repeats=3,seed_rule='20261225 + 100*fold + repeat (0..2)',threshold=.5,
        noise='Independent categorical cell replacement using original fold train domains; paired across models',
        test='Clean heldout evaluated once for all 30 saved models; no selection or tuning',
        limitations='Noise may violate feature dependencies. Test features were previously used for collision filtering.',
        script_sha256=digest(Path(__file__)),settings_sha256=digest(MODELS/'settings.json'))
    (OUT/'protocol.json').write_text(json.dumps(config,indent=2)+'\n')
    testp=DATA/'training_ready_v2/heldout_test.csv'
    test=pd.read_csv(testp); tx=test[cols].astype(str); ty=(test.Result==-1).astype(int)
    rows=[]; tests=[]
    for fold in range(1,6):
        folder=DATA/f'training_ready_v2/fold_{fold}'
        tr=pd.read_csv(folder/'train.csv'); val=pd.read_csv(folder/'validation.csv')
        x=val[cols].astype(str); y=(val.Result==-1).astype(int)
        domains={c:sorted(tr[c].astype(str).unique()) for c in cols}
        models=[]
        for v in range(1,7):
            m=CatBoostClassifier(); m.load_model(str(MODELS/f'fold_{fold}_experiment_{v}/model.cbm')); models.append(m)
            p=m.predict_proba(tx)[:,1]; tests.append(dict(fold=fold,experiment=v,**score(ty,p)))
            fpr,tpr,threshold=roc_curve(ty,p)
            pd.DataFrame(dict(fpr=fpr,tpr=tpr,threshold=threshold)).to_csv(OUT/f'test_roc_f{fold}_v{v}.csv',index=False)
        clean=[]
        for v,m in enumerate(models,1):
            s=score(y,m.predict_proba(x)[:,1]); clean.append(s)
            rows.append(dict(fold=fold,experiment=v,rate=0.,repeat=0,changed_fraction=0.,f1_drop=0.,**s))
        for rep in range(3):
            rng=np.random.default_rng(20261225+100*fold+rep)
            u=rng.random(x.shape); alt=rng.integers(0,2**31,size=x.shape)
            for rate in RATES[1:]:
                noisy=x.copy()
                for j,c in enumerate(cols):
                    orig=x[c].to_numpy(); a=orig.copy()
                    for value in domains[c]:
                        other=[z for z in domains[c] if z!=value]
                        if not other: continue
                        mask=(orig==value)&(u[:,j]<rate)
                        a[mask]=np.asarray(other,dtype=object)[alt[mask,j]%len(other)]
                    noisy[c]=a
                changed=float((noisy.to_numpy()!=x.to_numpy()).mean())
                for v,m in enumerate(models,1):
                    s=score(y,m.predict_proba(noisy)[:,1]); rows.append(dict(fold=fold,experiment=v,rate=rate,repeat=rep+1,changed_fraction=changed,f1_drop=clean[v-1]['f1']-s['f1'],**s))
        print('Evaluated fold',fold,flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT/'robustness_measurements.csv',index=False)
    measures=['f1','accuracy','precision','recall','roc_auc','log_loss','f1_drop','changed_fraction']
    fm=df.groupby(['experiment','rate','fold'])[measures].mean().reset_index()
    fm.to_csv(OUT/'robustness_fold_means.csv',index=False)
    fm.groupby(['experiment','rate'])[measures].agg(['mean','std']).to_csv(OUT/'robustness_summary.csv')
    t=pd.DataFrame(tests); t.to_csv(OUT/'test_metrics.csv',index=False)
    t.groupby('experiment').agg(['mean','std']).to_csv(OUT/'test_summary.csv')
    print('Evaluation saved:',OUT,flush=True)
    mem=[]
    for v in range(1,7):
        proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--memory-worker',str(v)],capture_output=True,text=True,check=True)
        mem.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    pd.DataFrame(mem).to_csv(OUT/'training_memory_fold1_repeats.csv',index=False)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--memory-worker': memory_worker(int(sys.argv[2]))
    else: main()
