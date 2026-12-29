"""Prepare grouped, fold-local phishing experiments without modifying source data."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ctgan import TVAE
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(__file__).resolve().parent.parent / 'data'
OUT = BASE / 'training_ready_v2'
SEED = 42
# Conservative subset of fields retained in the earlier reconstruction.
OBSERVED = {0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 18, 24, 25, 26, 28}
QUOTAS = {-1: 4898, 1: 6157}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keys(frame, cols):
    return set(map(tuple, frame[cols].to_numpy()))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def reconstruct(raw, train, cols, forbidden, folder):
    """Approximate manual rows; unknown fields use same-class fold-train donors."""
    obs = sorted(OBSERVED)
    weights = np.array([3 if j in {0, 1, 2, 3, 4, 5, 6, 10, 11, 18, 24, 25, 26, 28}
                        else 1 for j in obs])
    rows, provenance = [], []
    used = set(forbidden) | keys(train, cols)
    for idx, row in raw.iterrows():
        label = int(row.Result)
        donors = train[train.Result == label]
        values = donors[cols].to_numpy(dtype=int)
        target = row[cols].to_numpy(dtype=int)
        distance = ((values[:, obs] != target[obs]) * weights).sum(axis=1)
        for k in np.argsort(distance, kind='stable'):
            candidate = values[k].copy()
            candidate[obs] = target[obs]
            key = tuple(candidate)
            if key not in used:
                used.add(key)
                rows.append([*candidate, label])
                provenance.append(dict(manual_row=int(idx)+2, donor_train_row=int(donors.index[k])+2,
                                       distance=int(distance[k])))
                break
        else:
            raise RuntimeError(f'No eligible donor for manual row {idx+2}')
    pd.DataFrame(rows, columns=cols+['Result']).to_csv(folder/'manual_reconstructed.csv', index=False)
    pd.DataFrame(provenance).to_csv(folder/'manual_donors.csv', index=False)
    return pd.DataFrame(rows, columns=cols+['Result'])


def synthesize(train, cols, forbidden, fold, folder):
    used = set(forbidden) | keys(train, cols)
    domains = {c: set(train[c]) for c in cols}
    rows = []
    for label, quota in QUOTAS.items():
        seed = SEED + 100*fold + int(label == 1)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = TVAE(embedding_dim=32, compress_dims=(64,64), decompress_dims=(64,64),
                     batch_size=256, epochs=300, verbose=False, enable_gpu=False)
        model.set_random_state(seed)
        model.fit(train.loc[train.Result == label, cols], discrete_columns=cols)
        model.loss_values.to_csv(folder/f'loss_{label}.csv', index=False)
        n = 0
        for batch in range(200):
            model.set_random_state(seed + 10000 + batch)
            for row in model.sample(2000)[cols].itertuples(index=False, name=None):
                if any(pd.isna(v) or v not in domains[c] for c, v in zip(cols, row)):
                    continue
                key = tuple(int(v) for v in row)
                if key in used:
                    continue
                used.add(key); rows.append([*key, label]); n += 1
                if n == quota: break
            if n == quota: break
        if n != quota:
            raise RuntimeError(f'Fold {fold}, class {label}: only {n}/{quota}')
    pd.DataFrame(rows, columns=cols+['Result']).to_csv(folder/'synthetic.csv', index=False)


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dev_path = BASE/'cv5_grouped/development_folds.csv'
    test_path = BASE/'cv5_grouped/heldout_test.csv'
    manual_path = BASE/'splits_60_20_20/enrichment_pending_review.csv'
    dev = pd.read_csv(dev_path); test = pd.read_csv(test_path); raw = pd.read_csv(manual_path)
    cols = [c for c in test if c not in ('Result', 'Statistical_report')]
    assert len(cols) == 29 and len(raw) == 100
    test_keys = keys(test, cols)
    keep = ~dev[cols].apply(tuple, axis=1).isin(test_keys)
    removed = int((~keep).sum())
    dev = dev.loc[keep, cols+['Result']].reset_index(drop=True)
    groups = pd.factorize(pd.MultiIndex.from_frame(dev[cols]))[0]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(dev, dev.Result, groups))
    input_hashes = {str(p):digest(p) for p in (dev_path, test_path, manual_path)}
    protocol = dict(seed=SEED, features=cols, excluded=['Statistical_report'],
        input_sha256=input_hashes, removed_development_rows_matching_test=removed,
        manual='Approximate reconstruction, not original observations; same-class donors from fold train only',
        retained_manual_columns=[cols[j] for j in sorted(OBSERVED)],
        collision_policy='Group identical model features; reject synthetic/manual vectors matching held-out features. No held-out labels used for selection.',
        tvae=dict(epochs=300, batch_size=256, embedding_dim=32, hidden=[64,64], quotas=QUOTAS),
        small_synthetic='First 44 negative and 56 positive rows, fixed deterministic order')
    OUT.mkdir(exist_ok=True)
    proto = OUT/'protocol.json'
    if proto.exists():
        if json.loads(proto.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError('Inputs or protocol changed; choose a new output directory')
    else:
        if any(OUT.iterdir()): raise ValueError('Nonempty output without protocol')
        write_json(proto, protocol)
    test[cols+['Result']].to_csv(OUT/'heldout_test.csv', index=False)
    for fold, (ti, vi) in enumerate(splits, 1):
        folder = OUT/f'fold_{fold}'
        folder.mkdir(exist_ok=True)
        done = folder/'ready.json'
        if done.exists():
            report = json.loads(done.read_text())
            if all(digest(folder/name) == h for name,h in report['sha256'].items()):
                print('Already ready', fold, flush=True); continue
            raise ValueError(f'Changed files in {folder}')
        train = dev.iloc[ti][cols+['Result']].reset_index(drop=True)
        val = dev.iloc[vi][cols+['Result']].reset_index(drop=True)
        held = keys(val, cols) | test_keys
        assert not keys(train, cols) & held
        train.to_csv(folder/'train.csv', index=False)
        val.to_csv(folder/'validation.csv', index=False)
        manual = reconstruct(raw, train, cols, held, folder)
        synthesize(train, cols, held | keys(manual, cols), fold, folder)
        syn = pd.read_csv(folder/'synthetic.csv')
        small = pd.concat([syn[syn.Result == -1].sample(n=44, random_state=SEED),
                           syn[syn.Result == 1].sample(n=56, random_state=SEED)], ignore_index=True)
        small.to_csv(folder/'synthetic_small.csv', index=False)
        assert not keys(syn, cols) & (held | keys(train, cols) | keys(manual, cols))
        assert not keys(manual, cols) & held
        assert len(keys(syn, cols)) == sum(QUOTAS.values())
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != 'ready.json')
        write_json(done, dict(train=len(train), validation=len(val), manual=len(manual),
            synthetic=len(syn), sha256={p.name:digest(p) for p in files}))
        print('Ready fold', fold, 'train', len(train), 'validation', len(val), flush=True)
    print('All five folds ready:', OUT, flush=True)


if __name__ == '__main__':
    main()
