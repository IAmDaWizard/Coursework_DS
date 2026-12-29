"""Six audio variants, five speaker folds; inner selection, outer evaluation only."""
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
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             hamming_loss, accuracy_score)
from cnn_pilot_b32_lr0003_drop05_avgmax import CNN
from cnn_multilabel_pilot import DATA, load, read, sha

OUT = DATA / 'cnn_cv_selected34_v1'
SEED = 42
CFG = dict(lr=.001, weight_decay=.01, batch=32, dropout=.3, threshold=.2,
           max_epochs=15, patience=4, threads=4, inner_actors=3, seed=SEED,
           optimizer='AdamW', loss='weighted BCE', scheduler='plateau AUC',
           scheduler_factor=.5, scheduler_patience=2, min_lr=.0001)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def network():
    seed()
    model = CNN()
    for layer in model.modules():
        if isinstance(layer, nn.Dropout): layer.p = CFG['dropout']
    return model


def loader(x, y):
    return DataLoader(TensorDataset(x, y), batch_size=CFG['batch'], shuffle=True,
                      generator=torch.Generator().manual_seed(SEED))


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad(): logits = torch.cat([model(a) for a in x.split(CFG['batch'])])
    p = logits.sigmoid().numpy(); t = y.numpy(); pred = p >= CFG['threshold']
    per_class_auc = []
    for c in range(t.shape[1]):
        per_class_auc.append(float(roc_auc_score(t[:, c], p[:, c])) if len(np.unique(t[:, c])) == 2 else None)
    valid = [v for v in per_class_auc if v is not None]
    metrics = dict(val_loss=nn.functional.binary_cross_entropy_with_logits(logits, y).item(),
                   macro_f1=float(f1_score(t, pred, average='macro', zero_division=0)),
                   micro_f1=float(f1_score(t, pred, average='micro', zero_division=0)),
                   macro_auc=float(np.mean(valid)) if valid else None,
                   exact_match=float(accuracy_score(t, pred)), hamming_loss=float(hamming_loss(t, pred)),
                   per_class_f1=f1_score(t, pred, average=None, zero_division=0).tolist(),
                   per_class_precision=precision_score(t, pred, average=None, zero_division=0).tolist(),
                   per_class_recall=recall_score(t, pred, average=None, zero_division=0).tolist(),
                   per_class_auc=per_class_auc, support=t.sum(0).astype(int).tolist())
    return metrics, p


def train_epoch(model, opt, batches, lossfn, mean, std):
    model.train(); total = 0.; plain = 0.; n = 0
    for a, b in batches:
        opt.zero_grad(); logits = model((a - mean) / std); loss = lossfn(logits, b)
        loss.backward(); opt.step()
        total += loss.item() * len(b)
        plain += nn.functional.binary_cross_entropy_with_logits(logits.detach(), b).item() * len(b)
        n += len(b)
    return total / n, plain / n


def stats(x, reference_y):
    mean, std = x.mean(), x.std().clamp_min(1e-6)
    weight = (len(reference_y) - reference_y.sum(0)) / reference_y.sum(0).clamp_min(1)
    return mean, std, weight


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])


def run(folder, train_rows, val_rows, X, Y, index, fold, variant):
    start = time.perf_counter(); folder.mkdir(exist_ok=True)
    actors = sorted({r['actor'] for r in train_rows if r['role'] == 'original'})
    random.Random(SEED).shuffle(actors); inner = set(actors[:CFG['inner_actors']])
    inner_val = [r for r in train_rows if r['role'] == 'original' and r['actor'] in inner]
    inner_train = [r for r in train_rows if not (r['role'] == 'original' and r['actor'] in inner)]
    assert inner_val and inner_train
    def tensor(rows):
        ids = [index[r['sha256']] for r in rows]
        return X[ids], Y[ids]
    def original_y(rows):
        return Y[[index[r['sha256']] for r in rows if r['role'] == 'original']]
    tx, ty = tensor(inner_train); vx, vy = tensor(inner_val)
    mean, std, weight = stats(tx, original_y(inner_train))
    model = network(); opt = optimizer(model)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=.5, patience=2, min_lr=.0001)
    lossfn = nn.BCEWithLogitsLoss(pos_weight=weight); batches = loader(tx, ty)
    history = []; best = None; stale = 0
    for epoch in range(1, CFG['max_epochs'] + 1):
        lr = opt.param_groups[0]['lr']
        weighted, plain = train_epoch(model, opt, batches, lossfn, mean, std)
        m, _ = evaluate(model, (vx - mean) / std, vy)
        row = dict(epoch=epoch, lr=lr, train_weighted_loss=weighted, train_loss=plain, **m)
        history.append(row)
        key = (m['macro_f1'], m['macro_auc'] if m['macro_auc'] is not None else -1.)
        if best is None or key > best[0]: best = (key, epoch); stale = 0
        else: stale += 1
        sched.step(m['macro_auc'] if m['macro_auc'] is not None else m['macro_f1'])
        if stale >= CFG['patience']: break
    best_epoch = best[1]
    dump(folder / 'inner_history.json', history)
    dump(folder / 'split.json', dict(fold=fold, variant=variant, inner_validation_actors=sorted(inner),
        inner_validation_sha256=[r['sha256'] for r in inner_val],
        outer_validation_sha256=[r['sha256'] for r in val_rows],
        outer_train_sha256=[r['sha256'] for r in train_rows], best_epoch=best_epoch,
        inner_mean=mean.item(), inner_std=std.item(), inner_pos_weight=weight.tolist()))
    del tx, ty, vx, vy, batches, model, opt, sched
    # Refit on all outer training data for the inner-selected number of epochs.
    tx, ty = tensor(train_rows); mean, std, weight = stats(tx, original_y(train_rows))
    model = network(); opt = optimizer(model); lossfn = nn.BCEWithLogitsLoss(pos_weight=weight)
    batches = loader(tx, ty); refit = []
    for row in history[:best_epoch]:
        opt.param_groups[0]['lr'] = row['lr']
        weighted, plain = train_epoch(model, opt, batches, lossfn, mean, std)
        refit.append(dict(epoch=row['epoch'], lr=row['lr'], train_weighted_loss=weighted, train_loss=plain))
    dump(folder / 'refit_history.json', refit)
    torch.save(dict(state_dict=model.state_dict(), mean=mean, std=std, pos_weight=weight,
                    config=CFG, best_epoch=best_epoch), folder / 'model.pt')
    vx, vy = tensor(val_rows); m, p = evaluate(model, (vx - mean) / std, vy)
    with (folder / 'outer_predictions.csv').open('w', newline='') as f:
        fields = ['file_name', 'sha256'] + [f'true_{i:02d}' for i in range(1, 9)] + [f'p_{i:02d}' for i in range(1, 9)]
        w = csv.writer(f); w.writerow(fields)
        for r, t, prob in zip(val_rows, vy.numpy(), p): w.writerow([r['file_name'], r['sha256'], *t, *prob])
    m.update(fold=fold, variant=variant, best_epoch=best_epoch, inner_epochs=len(history),
             train_count=len(train_rows), validation_count=len(val_rows), seconds=time.perf_counter()-start,
             process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
             refit_mean=mean.item(), refit_std=std.item(), refit_pos_weight=weight.tolist())
    dump(folder / 'metrics.json', m)
    return m


def main():
    torch.set_num_threads(CFG['threads']); torch.use_deterministic_algorithms(True)
    plans = DATA / 'experiment_plans'
    files = [plans / f'fold_{f}_{s}.csv' for f in range(1, 6)
             for s in ['validation'] + [f'experiment_{v}' for v in range(1, 7)]]
    rows = {p.name: read(p) for p in files}
    union = {}
    for rs in rows.values():
        for r in rs: union.setdefault(r['sha256'], r)
    for f in range(1, 6):
        val = rows[f'fold_{f}_validation.csv']
        for v in range(1, 7):
            tr = rows[f'fold_{f}_experiment_{v}.csv']
            assert len({r['sha256'] for r in tr}) == len(tr)
            assert not ({r['sha256'] for r in tr} & {r['sha256'] for r in val})
            assert not ({r['actor'] for r in tr if r['role']=='original'} & {r['actor'] for r in val})
    here = Path(__file__)
    config = dict(config=CFG, script_sha256=sha(here), plans={p.name:sha(p) for p in files},
                  dependencies={name:sha(here.with_name(name)) for name in ['cnn_multilabel_pilot.py',
                    'cnn_pilot_b32_lr0003_drop05_avgmax.py','cnn_pilot_repro.py']},
                  torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(), device='cpu',
                  selection='inner original speakers: max macro F1 at .2, tie macro AUC; val loss monitoring only',
                  weighting='per phase, original training labels only; same rule for all variants',
                  limitation='Outer validation is single-label RAVDESS; synthetic labels are prompt targets. Manual and synthetic only in training. Process peak RSS is cumulative, not isolated per fold.')
    OUT.mkdir(exist_ok=True)
    if (OUT/'config.json').exists():
        if json.loads((OUT/'config.json').read_text()) != config: raise RuntimeError('Output configuration mismatch')
    else: dump(OUT/'config.json', config)
    print(f'Loading {len(union)} spectrograms', flush=True)
    index = {h:i for i,h in enumerate(union)}; X, Y = load(list(union.values()))
    results = []
    for f in range(1, 6):
        for v in range(1, 7):
            folder = OUT / f'fold_{f}_experiment_{v}'
            if (folder/'metrics.json').exists(): m = json.loads((folder/'metrics.json').read_text())
            else:
                print(f'Start fold {f}/5 variant {v}/6', flush=True)
                m = run(folder, rows[f'fold_{f}_experiment_{v}.csv'], rows[f'fold_{f}_validation.csv'], X, Y, index, f, v)
            results.append(m)
            print(f'Done {len(results)}/30 fold={f} variant={v} F1={m["macro_f1"]:.4f}', flush=True)
    fields = ['fold','variant','best_epoch','inner_epochs','train_count','validation_count','macro_f1','micro_f1',
              'macro_auc','val_loss','exact_match','hamming_loss','seconds','process_peak_rss_bytes']
    with (OUT/'fold_metrics.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(results)
    summary = []
    for v in range(1, 7):
        rs=[r for r in results if r['variant']==v]; item={'variant':v}
        for metric in ['macro_f1','micro_f1','macro_auc','val_loss','exact_match','hamming_loss','seconds']:
            a=np.array([r[metric] for r in rs], dtype=float)
            item[metric+'_mean']=float(a.mean()); item[metric+'_sd']=float(a.std(ddof=1))
        summary.append(item)
    dump(OUT/'summary.json', summary)
    print('FINISHED', flush=True)


if __name__ == '__main__': main()
