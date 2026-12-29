"""CNN from scratch, original RAVDESS only. Inner speaker split, no outer test."""
from pathlib import Path
import os
import csv, json, random, hashlib, time, platform, resource
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, roc_auc_score

DATA=Path(os.environ.get('VOICE_DATA_ROOT', Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice/data')).expanduser().resolve()
OUT=DATA/'cnn_pilot_v1'
SEED=42
CONFIG=dict(seed=SEED,epochs=15,batch_size=16,lr=.001,weight_decay=.0001,dropout=.3,patience=4,threshold=.5,shape=[64,96],threads=4)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(1,16),(16,32),(32,64)]:
            layers.extend([nn.Conv2d(a,b,3,stride=2,padding=1),nn.BatchNorm2d(b),nn.ReLU()])
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((4,1)),nn.Flatten(),nn.Dropout(CONFIG['dropout']),nn.Linear(256,8))
    def forward(self,x): return self.net(x)

def main():
    OUT.mkdir(exist_ok=False)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(CONFIG['threads'])
    source=DATA/'cv5_speaker/fold_1_train.csv'
    with source.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    actors=sorted({r['actor'] for r in rows}); random.Random(SEED).shuffle(actors); inner=set(actors[:3])
    X=[]; Y=[]; manifest=[]
    for r in rows:
        p=DATA/r['spectrogram_file_name']; x=np.load(p,allow_pickle=False).astype('float32')
        assert x.ndim==2 and x.shape[0]==128 and np.isfinite(x).all()
        x=np.pad(x,((0,0),(0,(-x.shape[1])%4)),mode='edge').reshape(64,2,-1,4).mean(axis=(1,3))
        x=nn.functional.adaptive_avg_pool2d(torch.from_numpy(x)[None,None],(64,96))[0]
        y=np.zeros(8,dtype='float32')
        for c in r['emotion_code'].split('|'): y[int(c)-1]=1
        X.append(x); Y.append(y); manifest.append(dict(file_name=r['file_name'],actor=r['actor'],partition='inner_validation' if r['actor'] in inner else 'train',sha256=r['sha256']))
    x=torch.stack(X); y=torch.from_numpy(np.stack(Y)); mask=torch.tensor([r['partition']=='train' for r in manifest])
    mean=x[mask].mean(); std=x[mask].std().clamp_min(1e-6); x=(x-mean)/std
    pdict=dict(config=CONFIG,train_actors=sorted(set(actors)-inner),validation_actors=sorted(inner),mean=mean.item(),std=std.item(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),device='cpu',limitation='Single-label original RAVDESS pilot; not a multilabel synthetic quality test.')
    (OUT/'config.json').write_text(json.dumps(pdict,indent=2)+'\n')
    with (OUT/'split.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=manifest[0]); w.writeheader(); w.writerows(manifest)
    tr=DataLoader(TensorDataset(x[mask],y[mask]),batch_size=CONFIG['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(SEED))
    va=DataLoader(TensorDataset(x[~mask],y[~mask]),batch_size=CONFIG['batch_size'])
    model=CNN(); opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay']); lossfn=nn.BCEWithLogitsLoss()
    best=float('inf'); stale=0; history=[]; start=time.perf_counter()
    for epoch in range(1,CONFIG['epochs']+1):
        model.train(); total=0
        for a,b in tr:
            opt.zero_grad(); loss=lossfn(model(a),b); loss.backward(); opt.step(); total+=loss.item()*len(b)
        model.eval(); vl=0; probs=[]; truth=[]
        with torch.no_grad():
            for a,b in va:
                logits=model(a); vl+=lossfn(logits,b).item()*len(b); probs.extend(logits.sigmoid().numpy()); truth.extend(b.numpy())
        p=np.array(probs); t=np.array(truth); vl/=len(va.dataset)
        row=dict(epoch=epoch,train_loss=total/len(tr.dataset),val_loss=vl,macro_f1=f1_score(t,p>=.5,average='macro',zero_division=0),micro_f1=f1_score(t,p>=.5,average='micro',zero_division=0),argmax_accuracy=float((t.argmax(1)==p.argmax(1)).mean()))
        history.append(row); print(json.dumps(row),flush=True)
        (OUT/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        if vl<best:
            best=vl; stale=0; bestrow=row
            torch.save(dict(state_dict=model.state_dict(),mean=mean,std=std,config=CONFIG),OUT/'best_model.pt')
        else: stale+=1
        if stale>=CONFIG['patience']: break
    report=dict(best=bestrow,epochs_run=len(history),seconds=time.perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FINISHED',json.dumps(report),flush=True)

if __name__=='__main__': main()
