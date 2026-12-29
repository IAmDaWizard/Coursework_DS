"""Frozen final evaluation of 30 CNN checkpoints; never trains or tunes."""
import csv
import argparse
import os
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import sklearn
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve, accuracy_score, hamming_loss, multilabel_confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VOICE = Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice'
sys.path.insert(0, str(VOICE / 'scripts'))
from cnn_cv_selected34 import network, load, read, DATA, CFG

ROOT = DATA / 'cnn_cv_selected34_v1'
OUT = Path(os.environ.get('AUDIO_EVAL_OUT', ROOT / 'final_test'))
TEST = DATA / 'cv5_speaker/heldout_test.csv'
SIGMAS = [0., .1, .3, .5]
BOOT_SEED = 42


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, obj): p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
def write_csv(p, rows):
    with p.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def scores(logits, y, weight):
    p=logits.sigmoid().numpy(); t=y.numpy(); z=p >= CFG['threshold']
    aucs=[float(roc_auc_score(t[:,c],p[:,c])) if len(np.unique(t[:,c]))==2 else None for c in range(8)]
    valid=[a for a in aucs if a is not None]
    m=dict(bce=F.binary_cross_entropy_with_logits(logits,y).item(),
           weighted_bce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=weight).item(),
           macro_f1=float(f1_score(t,z,average='macro',zero_division=0)),
           micro_f1=float(f1_score(t,z,average='micro',zero_division=0)),
           weighted_f1=float(f1_score(t,z,average='weighted',zero_division=0)),
           macro_precision=float(precision_score(t,z,average='macro',zero_division=0)),
           macro_recall=float(recall_score(t,z,average='macro',zero_division=0)),
           micro_precision=float(precision_score(t,z,average='micro',zero_division=0)),
           micro_recall=float(recall_score(t,z,average='micro',zero_division=0)),
           macro_auc=float(np.mean(valid)) if valid else None,
           exact_match=float(accuracy_score(t,z)), hamming_loss=float(hamming_loss(t,z)),
           label_accuracy=float((t==z).mean()), argmax_accuracy=float((t.argmax(1)==p.argmax(1)).mean()))
    return m,p,aucs


def infer(model, x):
    with torch.inference_mode(): return torch.cat([model(a) for a in x.split(CFG['batch'])])


def paired_bootstrap(truth, predictions, actors):
    # predictions: [variant, fold, example, class]; resample real actors jointly.
    groups=sorted(set(actors)); masks=np.array([[a==g for a in actors] for g in groups])
    z=predictions >= CFG['threshold']; t=truth.astype(bool)
    tp=np.einsum('vfnc,gn->vfgc',(z & t).astype(np.int64),masks.astype(np.int64))
    fp=np.einsum('vfnc,gn->vfgc',(z & ~t).astype(np.int64),masks.astype(np.int64))
    fn=np.einsum('vfnc,gn->vfgc',(~z & t).astype(np.int64),masks.astype(np.int64))
    def f1(counts):
        a,b,c=(np.einsum('vfgc,g->vfc',q,counts) for q in (tp,fp,fn))
        return np.divide(2*a,2*a+b+c,out=np.zeros_like(a,dtype=float),where=(2*a+b+c)!=0).mean(2).mean(1)
    observed=f1(np.ones(len(groups),dtype=int)); rng=np.random.default_rng(BOOT_SEED)
    samples=np.array([f1(np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))) for _ in range(2000)])
    result=[]
    for a,b in [(1,2),(1,3),(1,4),(1,5),(1,6),(2,3),(2,4),(5,6)]:
        delta=samples[:,b-1]-samples[:,a-1]
        result.append(dict(reference=a, variant=b, delta_macro_f1=float(observed[b-1]-observed[a-1]),
                           ci95_low=float(np.quantile(delta,.025)),ci95_high=float(np.quantile(delta,.975))))
    return dict(method='Paired actor-cluster percentile bootstrap, 2000 draws; mean F1 across 5 fixed models, not an ensemble.',
                seed=BOOT_SEED, groups=groups, limitation='Only five actors; intervals are exploratory and do not include training uncertainty.',
                comparisons=result)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT,
                        help="New output directory; existing results are never overwritten.")
    args = parser.parse_args()
    OUT = args.out.expanduser().resolve()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    rows=read(TEST); assert len(rows)==520 and len({r['sha256'] for r in rows})==520
    test_hash={r['sha256'] for r in rows}; actors=[r['actor'] for r in rows]; test_actors=set(actors)
    for f in range(1,6):
        for v in range(1,7):
            tr=read(DATA/'experiment_plans'/f'fold_{f}_experiment_{v}.csv')
            assert not test_hash.intersection(r['sha256'] for r in tr), 'Test hash overlap'
            assert not test_actors.intersection(r['actor'] for r in tr if r['role']=='original'), 'Actor overlap'
    if OUT.exists() and any(p.name != 'evaluate_audio_final_test34.py' for p in OUT.iterdir()):
        raise FileExistsError('Final test output already exists; refusing to overwrite')
    OUT.mkdir(exist_ok=True)
    models=[ROOT/f'fold_{f}_experiment_{v}'/'model.pt' for v in range(1,7) for f in range(1,6)]
    dump(OUT/'protocol.json',dict(test_sha256=digest(TEST), script_sha256=digest(Path(__file__)),
         model_sha256={str(p.relative_to(ROOT)):digest(p) for p in models}, threshold=CFG['threshold'],
         noise_sigmas=SIGMAS, noise_seed=BOOT_SEED, bootstrap_seed=BOOT_SEED,
         python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,
         device='cpu',note='Frozen models; no fitting or threshold selection. RAVDESS single-label test.'))
    x,y=load(rows); noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(BOOT_SEED))
    truth=y.numpy(); all_p=np.empty((6,5,len(rows),8),dtype=np.float32)
    metrics=[]; classes=[]; noise_rows=[]; rocs={}; start=time.perf_counter()
    for v in range(1,7):
        for f in range(1,6):
            ckpt=torch.load(ROOT/f'fold_{f}_experiment_{v}'/'model.pt',map_location='cpu',weights_only=True)
            model=network(); model.load_state_dict(ckpt['state_dict']); model.eval()
            z=(x-ckpt['mean'])/ckpt['std']; logits=infer(model,z)
            m,p,aucs=scores(logits,y,ckpt['pos_weight']); all_p[v-1,f-1]=p
            metrics.append(dict(variant=v,fold=f,**m))
            pred=p >= CFG['threshold']; cm=multilabel_confusion_matrix(truth,pred)
            pr=precision_score(truth,pred,average=None,zero_division=0)
            re=recall_score(truth,pred,average=None,zero_division=0)
            ff=f1_score(truth,pred,average=None,zero_division=0)
            rocrows=[]
            for c in range(8):
                tn,fp,fn,tp=cm[c].ravel()
                classes.append(dict(variant=v,fold=f,code=f'{c+1:02d}',precision=float(pr[c]),recall=float(re[c]),
                                    f1=float(ff[c]),auc=aucs[c],support=int(truth[:,c].sum()),
                                    tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
                if aucs[c] is not None:
                    a,b,th=roc_curve(truth[:,c],p[:,c])
                    rocrows.extend(dict(code=f'{c+1:02d}',fpr=float(i),tpr=float(j),threshold=float(k)) for i,j,k in zip(a,b,th))
            write_csv(OUT/f'roc_v{v}_f{f}.csv',rocrows)
            for sigma in SIGMAS:
                nm=m if sigma==0 else scores(infer(model,z+sigma*noise),y,ckpt['pos_weight'])[0]
                noise_rows.append(dict(variant=v,fold=f,noise_std=sigma,f1_drop=m['macro_f1']-nm['macro_f1'],**nm))
        print(f'Test variant {v}/6',flush=True)
    write_csv(OUT/'test_metrics.csv',metrics); write_csv(OUT/'per_class_metrics.csv',classes)
    write_csv(OUT/'noise_metrics.csv',noise_rows)
    np.savez_compressed(OUT/'predictions.npz',probabilities=all_p,truth=truth,
                        file_names=np.array([r['file_name'] for r in rows]),actors=np.array(actors))
    summary=[]
    for v in range(1,7):
        rs=[r for r in metrics if r['variant']==v]; item={'variant':v}
        for k in rs[0]:
            if k in ('variant','fold'): continue
            a=np.array([r[k] for r in rs],dtype=float); item[k+'_mean']=float(a.mean()); item[k+'_sd']=float(a.std(ddof=1))
        summary.append(item)
        fig,ax=plt.subplots(figsize=(8,6)); grid=np.linspace(0,1,201)
        for c in range(8):
            curves=[]
            for f in range(5):
                if len(np.unique(truth[:,c]))<2: continue
                fpr,tpr,_=roc_curve(truth[:,c],all_p[v-1,f,:,c]); curves.append(np.interp(grid,fpr,tpr))
            if curves: ax.plot(grid,np.mean(curves,axis=0),label=f'{c+1:02d}')
        ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='FPR',ylabel='TPR',title=f'Variant {v}: test ROC (mean of 5 folds)')
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/f'variant_{v}_roc.png',dpi=150); plt.close(fig)
    write_csv(OUT/'summary.csv',summary)
    dump(OUT/'paired_bootstrap.json',paired_bootstrap(truth,all_p,actors))
    print(f'FINISHED {len(metrics)} evaluations in {time.perf_counter()-start:.1f}s',flush=True)


if __name__ == '__main__': main()
