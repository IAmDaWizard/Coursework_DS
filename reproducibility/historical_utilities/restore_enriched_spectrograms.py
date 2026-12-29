import os
"""Recompute missing enriched Log-Mel features; never overwrite existing files."""
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

VOICE = (Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice')
DATA = VOICE / 'data'


def main():
    spec = importlib.util.spec_from_file_location('original_mel', VOICE / 'generate_log_mel_spectrograms.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with (DATA / 'labels_enriched_7_features.csv').open(encoding='utf-8-sig', newline='') as f:
        names = [r['file_name'] for r in csv.DictReader(f)]
    out = DATA / 'spectrograms'
    manifest = DATA / 'enriched_spectrograms_recomputed.csv'
    if len(names) != 200 or len(set(names)) != 200 or manifest.exists():
        raise ValueError('Unexpected inputs or manifest already exists')
    for name in names:
        if Path(name).name != name or not (DATA / 'enriched/audio' / name).is_file() or (out / (Path(name).stem + '.npy')).exists():
            raise ValueError('Missing WAV or existing feature: ' + name)
    torch.set_num_threads(1)
    transform = mod.build_log_mel_transform()
    out.mkdir(exist_ok=True)
    rows = []
    for name in names:
        wav = DATA / 'enriched/audio' / name
        features, _ = mod.create_log_mel(wav, transform)
        dest = out / (Path(name).stem + '.npy')
        with dest.open('xb') as f:
            np.save(f, features, allow_pickle=False)
        rows.append(dict(file_name=name, spectrogram_file='spectrograms/' + dest.name,
                         wav_sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                         origin='recomputed_with_generate_log_mel_spectrograms'))
    with manifest.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Recomputed {len(rows)} enriched spectrograms')


if __name__ == '__main__':
    main()
