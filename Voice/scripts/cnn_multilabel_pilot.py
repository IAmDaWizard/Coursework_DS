"""Scratch CNN pilot: fold-1 training originals + Qwen; manual composites for tuning only."""
import csv
import hashlib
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
from cnn_pilot_repro import CNN, DATA

OUT = DATA / 'cnn_multilabel_pilot_v1'
PLAN = DATA / 'experiment_plans/fold_1_experiment_5.csv'
MANUAL = DATA / 'manual_audio_verified.csv'
CONFIG = dict(seed=42, lr=.002, epochs=40, patience=4, batch_size=16,
              weight_decay=.0001, dropout=.3, threads=4, shape=[64, 96])

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(rows):
    xs, ys = [], []
    for r in rows:
        x = np.load(DATA / r['spectrogram_file_name'], allow_pickle=False).astype('float32')
        if x.ndim != 2 or x.shape[0] != 128 or not np.isfinite(x).all():
            raise ValueError(r['file_name'])
        x = np.pad(x, ((0, 0), (0, (-x.shape[1]) % 4)), mode='edge')
        x = x.reshape(64, 2, -1, 4).mean(axis=(1, 3))
        xs.append(nn.functional.adaptive_avg_pool2d(torch.from_numpy(x)[None, None], (64, 96))[0])
        y = np.zeros(8, dtype='float32')
        for c in r['emotion_code'].split('|'):
            y[int(c) - 1] = 1
        ys.append(y)
    return torch.stack(xs), torch.from_numpy(np.stack(ys))

def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    train, val = read(PLAN), read(MANUAL)
    assert {r['role'] for r in train} == {'original', 'synthetic'}
    assert not ({r['sha256'] for r in train} & {r['sha256'] for r in val})
    assert len({r['sha256'] for r in train}) == len(train)
    OUT.mkdir()
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(4)
    x, y = load(train); vx, vy = load(val)
    mean, std = x.mean(), x.std().clamp_min(1e-6)
    x = (x - mean) / std; vx = (vx - mean) / std
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    meta = dict(config=CONFIG, train_count=len(train), manual_validation_count=len(val),
                plan_sha256=sha(PLAN), manual_sha256=sha(MANUAL), script_sha256=sha(Path(__file__)),
                cnn_script_sha256=sha(Path(__file__).with_name('cnn_pilot_repro.py')),
                mean=mean.item(), std=std.item(), torch=torch.__version__, numpy=np.__version__,
                python=platform.python_version(), device='cpu',
                limitation='Manual validation is used for tuning, not independent test; Qwen labels are prompt targets.')
    (OUT / 'config.json').write_text(json.dumps(meta, indent=2) + '\n')
    for name, rows in [('train', train), ('manual_validation', val)]:
        with (OUT / (name + '.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['file_name', 'spectrogram_file_name', 'emotion_code', 'sha256'])
            w.writeheader(); w.writerows({k:r[k] for k in w.fieldnames} for r in rows)
    model = CNN()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    lossfn = nn.BCEWithLogitsLoss()
    best, stale, history, start = float('inf'), 0, [], time.perf_counter()
    for epoch in range(1, 41):
        model.train(); total = 0
        for a,b in loader:
            opt.zero_grad(); loss = lossfn(model(a), b); loss.backward(); opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(a) for a in vx.split(16)])
            vl = lossfn(logits, vy).item(); p = logits.sigmoid().numpy()
        row = dict(epoch=epoch, train_loss=total/len(y), val_loss=vl,
                   macro_f1=f1_score(vy, p >= .2, average='macro', zero_division=0),
                   micro_f1=f1_score(vy, p >= .2, average='micro', zero_division=0))
        history.append(row); print(json.dumps(row), flush=True)
        (OUT / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        if vl < best:
            best, stale, bestrow = vl, 0, row
            bestp = p.copy()
            torch.save(dict(state_dict=model.state_dict(), mean=mean, std=std, config=CONFIG), OUT / 'best_model.pt')
        else:
            stale += 1
        if stale >= 4:
            break
    grid = {str(t): dict(macro_f1=f1_score(vy, bestp >= t, average='macro', zero_division=0),
                         micro_f1=f1_score(vy, bestp >= t, average='micro', zero_division=0))
            for t in [.1,.15,.2,.25,.3,.4,.5,.6,.7]}
    report = dict(best=bestrow, epochs_run=len(history), threshold_grid=grid,
                  macro_roc_auc=roc_auc_score(vy, bestp, average='macro'),
                  seconds=time.perf_counter()-start, evaluation='manual validation only; threshold tuning, not test')
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print('FINISHED', json.dumps(report), flush=True)

if __name__ == '__main__':
    main()
