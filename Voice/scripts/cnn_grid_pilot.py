"""Finite, resumable audio CNN grid. Test is never loaded."""
import csv
import itertools
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score
from cnn_pilot_b32_lr0003_drop05_avgmax import CNN
from cnn_multilabel_pilot import DATA, PLAN, MANUAL, load, read, sha

OUT=DATA/'cnn_grid_pilot_v1'
FOLD=DATA/'experiment_plans/fold_1_validation.csv'
GRID=dict(lr=[.00075,.001,.0025],weight_decay=[.0001,.01,.1],batch=[32,64],
          dropout=[.3,.5],scheduler=['none','plateau'])
SEED=42
MAX_EPOCHS=15
PATIENCE=4

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')

def save_matrix(results):
    ranked=sorted(results,key=lambda r:(r['macro_auc'],r['macro_f1'], -r['val_loss']),reverse=True)
    write_json(OUT/'ranking.json',ranked)
    if ranked:
        with (OUT/'matrix.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(ranked[0])); w.writeheader(); w.writerows(ranked)
    return ranked

def main():
    torch.set_num_threads(4)
    plan=read(PLAN); val=read(MANUAL)
    train=[r for r in plan if r['role']=='original']+read(FOLD)+[r for r in plan if r['role']=='synthetic']
    assert len(train)==4931 and len(val)==200
    assert len({r['sha256'] for r in train})==len(train)
    assert not ({r['sha256'] for r in train}&{r['sha256'] for r in val})
    config=dict(grid=GRID,seed=SEED,max_epochs=MAX_EPOCHS,patience=PATIENCE,
        architecture='CNN avg+max, 3 blocks',loss='BCEWithLogitsLoss with train pos_weight',
        optimizer='AdamW',scheduler='ReduceLROnPlateau(max AUC, factor=.5, patience=2, min_lr=.0001)',
        selection='max macro ROC-AUC; ties macro F1 at 0.2 then lower unweighted BCE',
        train_original=1931,train_qwen=3000,manual_validation=200,
        script_sha256=sha(Path(__file__)),model_sha256=sha(Path(__file__).with_name('cnn_pilot_b32_lr0003_drop05_avgmax.py')),
        loader_sha256=sha(Path(__file__).with_name('cnn_multilabel_pilot.py')),
        plan_sha256=sha(PLAN),fold_sha256=sha(FOLD),manual_sha256=sha(MANUAL),
        torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),device='cpu',threads=4,
        note='Exploratory tuning on reused manual validation; test excluded. One seed, no independent estimate.')
    if OUT.exists():
        if not (OUT/'config.json').exists() or json.loads((OUT/'config.json').read_text())!=config:
            raise RuntimeError('Existing output has a different configuration; use a new output directory.')
    else:
        OUT.mkdir(); write_json(OUT/'config.json',config)
    x,y=load(train); vx,vy=load(val)
    mean,std=x.mean(),x.std().clamp_min(1e-6)
    x=(x-mean)/std; vx=(vx-mean)/std
    pos_weight=(len(y)-y.sum(0))/y.sum(0).clamp_min(1)
    keys=list(GRID); combinations=list(itertools.product(*(GRID[k] for k in keys)))
    results=[]
    for index,values in enumerate(combinations,1):
        params=dict(zip(keys,values)); folder=OUT/f'run_{index:03d}'; done=folder/'metrics.json'
        if done.exists():
            results.append(json.loads(done.read_text())); continue
        folder.mkdir(exist_ok=True)
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        model=CNN()
        for layer in model.modules():
            if isinstance(layer,nn.Dropout): layer.p=params['dropout']
        opt=torch.optim.AdamW(model.parameters(),lr=params['lr'],weight_decay=params['weight_decay'])
        scheduler=(torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,min_lr=.0001)
                   if params['scheduler']=='plateau' else None)
        lossfn=nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loader=DataLoader(TensorDataset(x,y),batch_size=params['batch'],shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))
        best_key=None; stale=0; history=[]; start=time.perf_counter()
        for epoch in range(1,MAX_EPOCHS+1):
            model.train(); total=0.; lr=opt.param_groups[0]['lr']
            for a,b in loader:
                opt.zero_grad(); loss=lossfn(model(a),b); loss.backward(); opt.step(); total+=loss.item()*len(b)
            model.eval()
            with torch.no_grad(): logits=torch.cat([model(a) for a in vx.split(32)])
            p=logits.sigmoid().numpy(); truth=vy.numpy()
            vl=nn.functional.binary_cross_entropy_with_logits(logits,vy).item()
            auc=float(roc_auc_score(truth,logits.numpy(),average='macro'))
            f1=float(f1_score(truth,p>=.2,average='macro',zero_division=0))
            row=dict(epoch=epoch,lr_used=lr,updates=epoch*len(loader),train_weighted_loss=total/len(y),
                     val_loss=vl,macro_auc=auc,macro_f1=f1,
                     micro_f1=float(f1_score(truth,p>=.2,average='micro',zero_division=0)))
            history.append(row); key=(auc,f1,-vl)
            if best_key is None or key>best_key:
                best_key=key; bestrow=row.copy(); stale=0
                torch.save(dict(state_dict=model.state_dict(),mean=mean,std=std,params=params,
                                pos_weight=pos_weight,seed=SEED),folder/'best_model.pt')
            else: stale+=1
            if scheduler: scheduler.step(auc)
            if stale>=PATIENCE: break
        write_json(folder/'history.json',history)
        result=dict(run=index,**params,best_epoch=bestrow['epoch'],epochs_run=len(history),
                    updates_at_best=bestrow['updates'],macro_auc=bestrow['macro_auc'],
                    macro_f1=bestrow['macro_f1'],micro_f1=bestrow['micro_f1'],val_loss=bestrow['val_loss'],
                    seconds=time.perf_counter()-start,checkpoint=str(folder/'best_model.pt'))
        write_json(done,result); results.append(result); save_matrix(results)
        print(f'{index}/{len(combinations)} AUC={result["macro_auc"]:.4f} F1={result["macro_f1"]:.4f}',flush=True)
    ranked=save_matrix(results); write_json(OUT/'winner.json',ranked[0])
    print('WINNER',json.dumps(ranked[0]),flush=True)

if __name__=='__main__': main()
