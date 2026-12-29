"""Descriptive acoustic audit of the saved Qwen audio; no model training.

Compare with manual composites within matching unordered emotion pairs.
Neither these distances nor t-SNE validate perceived emotions.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, welch

METRICS = ('duration_s', 'rms_dbfs', 'peak_dbfs', 'silence_fraction',
           'clipped_fraction', 'zcr', 'centroid_hz', 'rolloff85_hz', 'flatness')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ks_d(a, b):
    grid = np.unique(np.concatenate((a, b)))
    return float(np.max(np.abs(np.searchsorted(np.sort(a), grid, side='right') / len(a)
                               - np.searchsorted(np.sort(b), grid, side='right') / len(b))))


def w1(a, b):
    grid = np.unique(np.concatenate((a, b)))
    v = grid[:-1]
    return float(np.sum(np.abs(np.searchsorted(np.sort(a), v, side='right') / len(a)
                               - np.searchsorted(np.sort(b), v, side='right') / len(b)) * np.diff(grid)))


def baseline(data, out, rebuild=False):
    # Original train only; original labels are single-label, so comparisons are pooled.
    if not rebuild and ((out/'ravdess_train_features.csv').exists() or (out/'ravdess_comparison.json').exists()):
        raise SystemExit('Refusing to overwrite baseline output')
    train = read(data/'splits_speaker_60_20_20/train.csv')
    records = []
    for r in train:
        wav = data/r['relative_path']; spec = data/r['spectrogram_file_name']
        if not spec.exists(): spec = data/'spectrograms'/Path(r['spectrogram_file_name']).name
        if sha(wav) != r['sha256']: raise ValueError(f'WAV hash mismatch: {wav}')
        values, _ = features(wav, spec)
        records.append(dict(file_name=r['file_name'], **values))
    synth = [r for r in read(out/'acoustic_features.csv') if r['group']=='synthetic']
    result = {}
    for metric in METRICS:
        a = np.array([float(r[metric]) for r in records]); b = np.array([float(r[metric]) for r in synth])
        result[metric] = dict(ravdess_train_median=float(np.median(a)),
            synthetic_median=float(np.median(b)), wasserstein=w1(a,b), ks_D=ks_d(a,b))
    write_csv(out/'ravdess_train_features.csv', records)
    (out/'ravdess_comparison.json').write_text(json.dumps(dict(ravdess_train_files=len(records),
        synthetic_files=len(synth), metrics=result, limitation='Pooled descriptive comparison: RAVDESS is single-label, '
        'English speech/song; Qwen is multilingual and uses one synthetic voice. Not an emotion-accuracy test.'),
        ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('RAVDESS train baseline saved:', len(records), flush=True)


def features(path, spec):
    sr, raw = wavfile.read(path)
    if not raw.size or sr <= 0:
        raise ValueError(f'Empty WAV: {path}')
    if raw.dtype.kind in 'iu':
        info = np.iinfo(raw.dtype)
        if raw.dtype.kind == 'u':
            mid = (info.max + 1) / 2
            x = (raw.astype('float64') - mid) / mid
        else:
            x = raw.astype('float64') / (info.max + 1)
        clipped = float(np.mean((raw == info.min) | (raw == info.max)))
    elif raw.dtype.kind == 'f':
        x = raw.astype('float64'); clipped = float(np.mean(np.abs(x) >= 1))
    else:
        raise ValueError(f'Unsupported WAV dtype: {path}')
    if not np.isfinite(x).all(): raise ValueError(f'Non-finite WAV: {path}')
    if x.ndim == 2: x = x.mean(axis=1)
    if x.ndim != 1: raise ValueError(f'Invalid WAV shape: {path}')
    duration = len(x) / sr
    # Explicit ufuncs avoid temporary-array reuse changing x on some runtimes.
    rms = np.sqrt(np.mean(np.square(x))); peak = np.max(np.abs(x))
    d = gcd(sr, 16000)
    y = resample_poly(x, 16000//d, sr//d)
    frame = 320
    n = len(y)//frame
    silence = float(np.mean(np.sqrt(np.mean(np.square(y[:n*frame].reshape(n, frame)), axis=1)) < 10**(-45/20))) if n else 1.
    freq, power = welch(y, fs=16000, nperseg=min(1024, len(y)))
    power = np.maximum(power, 1e-20)
    centroid = np.sum(np.multiply(freq, power))/power.sum()
    roll = freq[min(np.searchsorted(np.cumsum(power), .85*power.sum()), len(freq)-1)]
    mel = np.load(spec, allow_pickle=False)
    if mel.ndim != 2 or mel.shape[0] != 128 or not np.isfinite(mel).all():
        raise ValueError(f'Invalid log-mel: {spec}')
    embedding = np.concatenate((mel.mean(axis=1), mel.std(axis=1)))
    return dict(duration_s=duration, rms_dbfs=20*np.log10(max(rms, 1e-12)),
                peak_dbfs=20*np.log10(max(peak, 1e-12)), silence_fraction=silence,
                clipped_fraction=clipped, zcr=float(np.mean(np.signbit(y[1:]) != np.signbit(y[:-1]))),
                centroid_hz=centroid, rolloff85_hz=roll,
                flatness=float(np.exp(np.mean(np.log(power)))/np.mean(power))), embedding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voice-root', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--resume-partial', action='store_true')
    ap.add_argument('--baseline-only', action='store_true')
    ap.add_argument('--rebuild-own', action='store_true', help='Rebuild only this script’s known output files')
    args = ap.parse_args()
    data = args.voice_root.resolve()/'data'
    qwen = data/'qwen_3000'; out = qwen/'quality_assessment_v1'
    if args.baseline_only:
        baseline(data, out, args.rebuild_own); return
    if args.rebuild_own:
        known = {'acoustic_features.csv','metrics_by_pair.csv','summary.json','tsne.png',
                 'ravdess_train_features.csv','ravdess_comparison.json','README.md'}
        if not out.is_dir() or not {p.name for p in out.iterdir()} <= known:
            raise SystemExit('Unexpected output files; refusing rebuild')
    if out.exists() and not args.rebuild_own and not (args.resume_partial and
            {p.name for p in out.iterdir()} == {'acoustic_features.csv', 'metrics_by_pair.csv'}):
        raise SystemExit(f'Refusing to overwrite {out}')
    manual = read(data/'manual_audio_verified.csv'); synth = read(qwen/'labels.csv')
    records, embeddings = [], []
    for group, rows in [('manual', manual), ('synthetic', synth)]:
        for row in rows:
            if group == 'manual':
                wav = data/row['relative_path']; spec = data/row['spectrogram_file_name']
                code = row['emotion_code']; language = 'external'
            else:
                wav = qwen/row['file_name']; spec = qwen/row['spectrogram_file']
                code = row['emotion_codes']; language = row['language']
            if sha(wav) != row['sha256']: raise ValueError(f'WAV hash mismatch: {wav}')
            pair = '|'.join(sorted(code.split('|')))
            if len(pair.split('|')) != 2: raise ValueError(f'Invalid pair: {code}')
            values, emb = features(wav, spec)
            records.append(dict(group=group, file_name=wav.name, pair=pair, language=language, **values))
            embeddings.append(emb)
        print(f'Checked {group}: {len(rows)}', flush=True)
    groups = defaultdict(lambda: defaultdict(list))
    for i,r in enumerate(records): groups[r['pair']][r['group']].append(i)
    comparisons = []
    for pair,g in sorted(groups.items()):
        if not g['manual'] or not g['synthetic']: continue
        for metric in METRICS:
            a = np.array([records[i][metric] for i in g['manual']])
            b = np.array([records[i][metric] for i in g['synthetic']])
            comparisons.append(dict(pair=pair, metric=metric, n_manual=len(a), n_synthetic=len(b),
                manual_median=float(np.median(a)), synthetic_median=float(np.median(b)),
                wasserstein=w1(a,b),
                ks_D=ks_d(a,b)))
    pooled = {}
    for metric in METRICS:
        a = np.array([r[metric] for r in records if r['group']=='manual'])
        b = np.array([r[metric] for r in records if r['group']=='synthetic'])
        pooled[metric] = dict(manual_median=float(np.median(a)), synthetic_median=float(np.median(b)),
                             wasserstein=w1(a,b), ks_D=ks_d(a,b))
    summary = dict(manual_files=len(manual), synthetic_files=len(synth),
        verified_wav_hashes=len(records), valid_logmel=len(records),
        shared_pairs=len({r['pair'] for r in comparisons}),
        synthetic_seed_status=dict(Counter(r.get('seed_status','unknown') for r in synth)),
        pooled_metrics=pooled,
        synthetic_with_full_scale_samples=int(sum(r['clipped_fraction'] > 0 for r in records if r['group']=='synthetic')),
        synthetic_near_silent=int(sum(r['rms_dbfs'] < -60 for r in records if r['group']=='synthetic')),
        limitations=['Descriptive distances, not emotion recognition accuracy or a pass threshold.',
                     'Manual clips are crossfaded external recordings, not an independent gold standard.',
                     'Speaker, language and recording conditions differ; pooled comparisons are confounded.',
                     'Two prompted emotions need independent listening validation.',
                     'Seed recorded per segment for 30 files only; unknown for the remaining 2970.'])
    out.mkdir(exist_ok=args.resume_partial or args.rebuild_own)
    write_csv(out/'acoustic_features.csv', records)
    write_csv(out/'metrics_by_pair.csv', comparisons)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    # Balanced, pair-stratified visualization of pooled log-mel statistics.
    from sklearn.preprocessing import StandardScaler
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(42); selected = []
    for _,g in sorted(groups.items()):
        n = min(5, len(g['manual']), len(g['synthetic']))
        for name in ('manual','synthetic'):
            if n: selected.extend(rng.choice(g[name], n, replace=False).tolist())
    if len(selected) >= 6:
        x = StandardScaler().fit_transform(np.array(embeddings)[selected])
        xy = TSNE(n_components=2, perplexity=min(30, (len(x)-1)/3), init='pca',
                  learning_rate='auto', random_state=42).fit_transform(x)
        fig, ax = plt.subplots(figsize=(8,6))
        for name in ('manual','synthetic'):
            mask = np.array([records[i]['group']==name for i in selected])
            ax.scatter(xy[mask,0],xy[mask,1],s=15,alpha=.65,label=name)
        ax.set_title('t-SNE: log-mel mean/std, balanced by emotion pair'); ax.legend()
        fig.tight_layout(); fig.savefig(out/'tsne.png',dpi=150); plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2), flush=True)


if __name__ == '__main__': main()
