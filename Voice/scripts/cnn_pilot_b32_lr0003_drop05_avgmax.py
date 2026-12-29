"""Controlled audio pilot: average + max pooling, no held-out test."""
import csv
import json
import platform
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score
from cnn_pilot_repro import CNN as BaseCNN, DATA
from cnn_multilabel_pilot import load, read, sha, PLAN, MANUAL

OUT = DATA / 'cnn_pilot_b32_lr0003_drop05_avgmax_v1'
CONFIG = dict(seed=42, lr=.0003, batch_size=32, dropout=.5, weight_decay=.0001,
              epochs=40, patience=4, threads=4, shape=[64,96], threshold=.2, pooling='avg_max')

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(*list(BaseCNN().net.children())[:9])
        self.avg=nn.AdaptiveAvgPool2d((4,1))
        self.max=nn.AdaptiveMaxPool2d((4,1))
        self.head=nn.Sequential(nn.Dropout(CONFIG['dropout']),nn.Linear(512,8))

    def forward(self,x):
        z=self.features(x)
        return self.head(torch.cat([self.avg(z).flatten(1),self.max(z).flatten(1)],dim=1))

def main():
    if OUT.exists(): raise FileExistsError(OUT)
    old = json.loads((DATA/'cnn_multilabel_pilot_v1/config.json').read_text())
    assert sha(PLAN)==old['plan_sha256'] and sha(MANUAL)==old['manual_sha256']
    train, val = read(PLAN), read(MANUAL)
    assert {r['role'] for r in train} == {'original','synthetic'}
    assert not ({r['sha256'] for r in train} & {r['sha256'] for r in val})
    OUT.mkdir()
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(4)
    x,y=load(train); vx,vy=load(val)
    mean,std=x.mean(),x.std().clamp_min(1e-6)
    x=(x-mean)/std; vx=(vx-mean)/std
    loader=DataLoader(TensorDataset(x,y),batch_size=32,shuffle=True,
                      generator=torch.Generator().manual_seed(42))
    meta=dict(config=CONFIG,train_count=len(train),manual_validation_count=len(val),
              plan_sha256=sha(PLAN),manual_sha256=sha(MANUAL),script_sha256=sha(Path(__file__)),
              cnn_script_sha256=sha(Path(__file__).with_name('cnn_pilot_repro.py')),
              loader_sha256=sha(Path(__file__).with_name('cnn_multilabel_pilot.py')),
              mean=mean.item(),std=std.item(),torch=torch.__version__,numpy=np.__version__,
              python=platform.python_version(),device='cpu',
              limitation='Manual validation reused for tuning; no independent test. Qwen labels are generation targets.')
    (OUT/'config.json').write_text(json.dumps(meta,indent=2)+'\n')
    for name,rs in [('train',train),('manual_validation',val)]:
        with (OUT/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['file_name','spectrogram_file_name','emotion_code','sha256'])
            w.writeheader(); w.writerows({k:r[k] for k in w.fieldnames} for r in rs)
    model=CNN()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout): layer.p=CONFIG['dropout']
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    lossfn=nn.BCEWithLogitsLoss(); best=float('inf'); stale=0; history=[]; start=time.perf_counter()
    for epoch in range(1,41):
        model.train(); total=0
        for a,b in loader:
            opt.zero_grad(); loss=lossfn(model(a),b); loss.backward(); opt.step()
            total+=loss.item()*len(b)
        model.eval()
        with torch.no_grad():
            logits=torch.cat([model(a) for a in vx.split(32)])
            vl=lossfn(logits,vy).item(); p=logits.sigmoid().numpy()
        row=dict(epoch=epoch,train_loss=total/len(y),val_loss=vl,
                 macro_f1=f1_score(vy,p>=.2,average='macro',zero_division=0),
                 micro_f1=f1_score(vy,p>=.2,average='micro',zero_division=0))
        history.append(row); print(json.dumps(row),flush=True)
        (OUT/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        if vl<best:
            best,stale,bestrow,bestp=vl,0,row,p.copy()
            torch.save(dict(state_dict=model.state_dict(),mean=mean,std=std,config=CONFIG),OUT/'best_model.pt')
        else: stale+=1
        if stale>=4: break
    grid={str(t):dict(macro_f1=f1_score(vy,bestp>=t,average='macro',zero_division=0),
                      micro_f1=f1_score(vy,bestp>=t,average='micro',zero_division=0))
          for t in [.05,.1,.15,.2,.25,.3,.4,.5]}
    report=dict(best=bestrow,epochs_run=len(history),threshold_grid=grid,
                macro_roc_auc=roc_auc_score(vy,bestp,average='macro'),
                seconds=time.perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                evaluation='Manual validation only; no test.')
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FINISHED',json.dumps(report),flush=True)

if __name__=='__main__': main()
