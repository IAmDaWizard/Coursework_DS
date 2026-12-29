import os
"""Restore user-provided RAVDESS, recompute features, and build speaker-disjoint plans.

No original WAV or existing dataset is overwritten. Outputs are new artifacts.
"""
import csv
import hashlib
import importlib.util
import json
import random
import re
import shutil
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

VOICE = (Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice')
DATA = VOICE / 'data'
SOURCE = (Path(os.environ.get('COURSEWORK_IMPORTS_DIR', Path(__file__).resolve().parents[2] / 'imports')) / 'Voice')


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    if not rows:
        raise ValueError(f'Empty output: {p}')
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(p, value):
    with p.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    labels = read(DATA / 'labels.csv')
    label_map = {r['file_name']: r for r in labels}
    votes = {r['file_name']: r['consensus'] for r in read(DATA / 'annotation_agreement/consensus_proposals.csv')}
    src = SOURCE / 'original'
    files = sorted(p for p in src.rglob('*.wav') if not p.name.startswith('._'))
    if len(files) != 2452 or len({p.name for p in files}) != 2452:
        raise ValueError('Unexpected RAVDESS count or duplicate names')
    for p in files:
        codes = p.stem.split('-')
        if len(codes) != 7 or p.name not in label_map:
            raise ValueError('Unknown filename: ' + p.name)
        r = label_map[p.name]
        if r['ravdess_emotion_code'] != codes[2] or r['actor_id'] != codes[6]:
            raise ValueError('Label mismatch: ' + p.name)
    manual_names = sorted(votes)
    if len(manual_names) != 200:
        raise ValueError('Unexpected manual count')
    for name in manual_names:
        a = SOURCE / 'enriched/audio' / name
        b = DATA / 'enriched/audio' / name
        if not a.is_file() or not b.is_file() or digest(a) != digest(b):
            raise ValueError('Manual WAV differs: ' + name)
        if not re.fullmatch(r'0[1-8]\|0[1-8]', votes[name]):
            raise ValueError('Invalid consensus: ' + name)
    print('Validated filenames, original emotion/actor codes and 200 manual WAV hashes', flush=True)
    if not (DATA / 'original').exists():
        shutil.copytree(src, DATA / 'original', copy_function=shutil.copy2,
                        ignore=shutil.ignore_patterns('.DS_Store', '._*', '__MACOSX'))
        print('Copied 2452 original WAV files', flush=True)
    else:
        for p in files:
            copied = DATA / p.relative_to(SOURCE)
            if not copied.is_file() or digest(copied) != digest(p):
                raise ValueError('Existing original differs from supplied file: ' + str(copied))
        print('Verified previously copied original WAV files', flush=True)
    spec = importlib.util.spec_from_file_location('mel', VOICE / 'generate_log_mel_spectrograms.py')
    mel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mel)
    torch.set_num_threads(1)
    transform = mel.build_log_mel_transform()
    out = DATA / 'spectrograms'
    out.mkdir(exist_ok=True)
    originals, manual, hashes = [], [], {}
    for i, p in enumerate(files, 1):
        wav = DATA / p.relative_to(SOURCE)
        with wave.open(str(wav), 'rb') as f:
            sr, channels, frames = f.getframerate(), f.getnchannels(), f.getnframes()
            if frames <= 0 or f.getsampwidth() != 2:
                raise ValueError('Invalid PCM: ' + str(wav))
        h = digest(wav)
        duplicate_of = hashes.get(h, '')
        if duplicate_of and Path(duplicate_of).stem.split('-')[6] != p.stem.split('-')[6]:
            raise ValueError('Duplicate spans different speakers: ' + str(wav))
        hashes.setdefault(h, p.name)
        dest = out / (p.stem + '.npy')
        if dest.exists():
            x = np.load(dest, allow_pickle=False)
            if x.ndim != 2 or x.shape[0] != 128 or not np.isfinite(x).all():
                raise ValueError('Invalid existing feature: ' + str(dest))
        else:
            x, _ = mel.create_log_mel(wav, transform)
            with dest.open('xb') as f:
                np.save(f, x, allow_pickle=False)
        originals.append(dict(file_name=p.name, relative_path=wav.relative_to(DATA).as_posix(),
            spectrogram_file_name='spectrograms/' + dest.name, emotion_code=p.stem.split('-')[2],
            actor=p.stem.split('-')[6], sha256=h, sample_rate=sr, channels=channels,
            duration_seconds=round(frames/sr, 6), duplicate_of=duplicate_of))
        if i % 250 == 0:
            print(f'Features {i}/2452', flush=True)
    for name in manual_names:
        wav = DATA / 'enriched/audio' / name
        feat = out / (Path(name).stem + '.npy')
        if not feat.is_file():
            raise FileNotFoundError(feat)
        manual.append(dict(file_name=name, relative_path='enriched/audio/' + name,
            spectrogram_file_name='spectrograms/' + feat.name, emotion_code=votes[name],
            actor='external', sha256=digest(wav)))
    write_csv(DATA / 'ravdess_verified_manifest.csv', originals)
    write_csv(DATA / 'manual_audio_verified.csv', manual)
    build_splits(originals, manual, hashes)
    print('Completed features, audit and experiment plans', flush=True)


def build_splits(originals, manual, hashes):
    rng = random.Random(42)
    actors = sorted({r['actor'] for r in originals})
    if len(actors) != 24:
        raise ValueError('Expected 24 actors')
    counts = {a: Counter(r['emotion_code'] for r in originals if r['actor'] == a) for a in actors}
    total = sum(counts.values(), Counter())
    best = None
    for _ in range(10000):
        order = rng.sample(actors, len(actors))
        groups = [order[:14], order[14:19], order[19:]]
        score = sum(sum(((sum(counts[a][k] for a in g) - ratio*total[k])/total[k])**2
                        for k in total) for g, ratio in zip(groups, (.6, .2, .2)))
        if best is None or score < best[0]:
            best = score, groups
    assignment = {a: s for s, g in zip(('train', 'val', 'test'), best[1]) for a in g}
    split_dir = DATA / 'splits_speaker_60_20_20'
    cv_dir = DATA / 'cv5_speaker'
    plan_dir = DATA / 'experiment_plans'
    for p in (split_dir, cv_dir, plan_dir, DATA/'ravdess_audit.json'):
        if p.exists():
            raise FileExistsError(p)
    split_dir.mkdir()
    split_rows = [dict(r, split=assignment[r['actor']]) for r in originals if not r['duplicate_of']]
    for s in ('train', 'val', 'test'):
        write_csv(split_dir / (s + '.csv'), [r for r in split_rows if r['split'] == s])
    write_csv(split_dir / 'audio_audit.csv', split_rows)
    stats = {s: dict(files=sum(r['split'] == s for r in split_rows), actors=sorted(g))
             for s, g in zip(('train', 'val', 'test'), best[1])}
    write_json(split_dir / 'report.json', dict(seed=42, strategy='14/5/5 speakers; approximate 60/20/20', splits=stats))
    dev = [r for r in split_rows if r['split'] != 'test']
    devactors = sorted({r['actor'] for r in dev})
    rng.shuffle(devactors)
    devactors.sort(key=lambda a: -sum(counts[a].values()))
    fold_counts = [Counter() for _ in range(5)]
    fold_by_actor = {}
    for a in devactors:
        i = min(range(5), key=lambda i: (sum((fold_counts[i][k]+counts[a][k])**2 / total[k] for k in total), i))
        fold_by_actor[a] = i + 1
        fold_counts[i].update(counts[a])
    cv_dir.mkdir()
    cv = [dict(r, cv_fold=fold_by_actor[r['actor']]) for r in dev]
    write_csv(cv_dir / 'development_folds.csv', cv)
    write_csv(cv_dir / 'heldout_test.csv', [r for r in split_rows if r['split'] == 'test'])
    for fold in range(1, 6):
        for part in ('train', 'validation'):
            write_csv(cv_dir / f'fold_{fold}_{part}.csv',
                      [r for r in cv if (r['cv_fold'] == fold) == (part == 'validation')])
    synth_root = DATA / 'qwen_3000'
    synth = read(synth_root / 'labels.csv')
    if len(synth) != 3000:
        raise ValueError('Expected 3000 synthetic rows')
    synth_rows = []
    for r in synth:
        wav, feat = synth_root / r['file_name'], synth_root / r['spectrogram_file']
        if not wav.is_file() or not feat.is_file() or digest(wav) != r['sha256']:
            raise ValueError('Invalid synthetic file: ' + r['file_name'])
        if r['sha256'] in hashes:
            raise ValueError('Synthetic matches original WAV')
        synth_rows.append(dict(file_name=wav.name, relative_path=wav.relative_to(DATA).as_posix(),
            spectrogram_file_name=feat.relative_to(DATA).as_posix(), emotion_code=r['emotion_codes'],
            actor='qwen', sha256=r['sha256']))
    groups = defaultdict(list)
    for r in synth_rows:
        groups[tuple(sorted(r['emotion_code'].split('|')))].append(r)
    for v in groups.values():
        rng.shuffle(v)
    small = []
    while len(small) < 200:
        for k in sorted(groups):
            if groups[k] and len(small) < 200:
                small.append(groups[k].pop())
    plan_dir.mkdir()
    for fold in range(1, 6):
        train = [r for r in cv if r['cv_fold'] != fold]
        val = [r for r in cv if r['cv_fold'] == fold]
        write_csv(plan_dir / f'fold_{fold}_validation.csv', [dict(role='original', **{k:v for k,v in r.items() if k not in ('split','cv_fold')}) for r in val])
        base = [dict(role='original', **{k:v for k,v in r.items() if k not in ('split','cv_fold')}) for r in train]
        for variant, (add_manual, size) in enumerate(((False,0),(True,0),(False,200),(True,200),(False,3000),(True,3000)), 1):
            rows = base + ([dict(role='manual', **r) for r in manual] if add_manual else [])
            rows += [dict(role='synthetic', **r) for r in (small if size == 200 else synth_rows if size else [])]
            write_csv(plan_dir / f'fold_{fold}_experiment_{variant}.csv', rows)
    write_json(DATA / 'ravdess_audit.json', dict(original=len(originals), manual=len(manual), synthetic=len(synth_rows),
        labels='RAVDESS filename emotion and actor codes checked against recovered metadata; not listening validation',
        duplicate_originals=[r['file_name'] for r in originals if r['duplicate_of']],
        splits=stats, cv='5 speaker-disjoint folds on development; held-out test excluded',
        augmentation='Manual and synthetic only in train; no synthetic in validation/test',
        plans='experiment_plans: role and paths relative to Voice/data; adapt training loader before use',
        limitation='Emotion labels on Qwen are generation targets, not independent listening validation'))


if __name__ == '__main__':
    main()
