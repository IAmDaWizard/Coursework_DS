"""Read-only WAV audit and speaker-disjoint RAVDESS manifests."""
from pathlib import Path
import csv, hashlib, json, random
from collections import Counter, defaultdict
import numpy as np
from scipy.io import wavfile
R=Path(__file__).resolve().parent
O=R/'data/splits_speaker_60_20_20'
def write(name,rows):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    labels={r['file_name']:r for r in csv.DictReader((R/'data/labels.csv').open(encoding='utf-8-sig'))}
    records=[];errors=[]
    for p in sorted((R/'data/original').rglob('*.wav')):
        if p.name.startswith('._'):continue
        codes=list(map(int,p.stem.split('-')))
        raw=p.read_bytes(); h=hashlib.sha256(raw).hexdigest()
        sr,pcm=wavfile.read(p);subtype=str(pcm.dtype)
        x=pcm.astype('float64')
        if pcm.dtype.kind=='i':x/=float(2**(pcm.dtype.itemsize*8-1))
        elif pcm.dtype.kind=='u':x=(x-128)/128
        if x.ndim==1:x=x[:,None]
        assert np.isfinite(x).all() and len(x)>0,p
        if p.name not in labels or int(labels[p.name]['emotion_code'])!=codes[2]:errors.append(p.name)
        records.append(dict(file_name=p.name,relative_path=str(p.relative_to(R/'data')),
            actor=codes[6],emotion_code=codes[2],vocal_channel=codes[1],
            spectrogram_file_name=labels.get(p.name,{}).get('spectrogram_file_name',''),
            sample_rate=sr,channels=x.shape[1],frames=len(x),duration_seconds=len(x)/sr,
            subtype=subtype,peak=float(np.abs(x).max()),
            samples_at_full_scale=int((np.abs(x)>=1).sum()),
            silent=bool(np.max(np.abs(x))==0),sha256=h,
            decoded_sha256=hashlib.sha256(str(sr).encode()+str(x.shape).encode()+x.tobytes()).hexdigest()))
    assert len(records)==2452 and not errors
    actors=sorted({r['actor'] for r in records});assert len(actors)==24
    # 14/5/5 speakers approximates 60/20/20; balance class and speech/song counts.
    features=[('emotion_code',i) for i in range(1,9)]+[('vocal_channel',i) for i in [1,2]]
    totals=np.array([sum(r[k]==v for r in records) for k,v in features])
    vectors={a:np.array([sum(r[k]==v and r['actor']==a for r in records) for k,v in features]) for a in actors}
    rng=random.Random(42);best=None
    for _ in range(10000):
        order=rng.sample(actors,len(actors));groups=[order[:14],order[14:19],order[19:]]
        score=0
        for g,ratio in zip(groups,[.6,.2,.2]):
            score+=float(np.square((sum((vectors[a] for a in g))-ratio*totals)/totals).sum())
            score+=.01*(sum(a%2 for a in g)-len(g)/2)**2
        if best is None or score<best[0]:best=(score,groups)
    assign={a:s for s,g in zip(['train','val','test'],best[1]) for a in g}
    # Hash-identical recordings must not cross splits; fail rather than leak.
    for key in ['sha256','decoded_sha256']:
        d=defaultdict(set)
        for r in records:d[r[key]].add(assign[r['actor']])
        assert all(len(s)==1 for s in d.values()),'Cross-split duplicate'
    O.mkdir(exist_ok=False)
    for r in records:r['split']=assign[r['actor']]
    write('audio_audit.csv',records)
    stats={}
    for s in ['train','val','test']:
        subset=[r for r in records if r['split']==s];write(s+'.csv',subset)
        stats[s]=dict(files=len(subset),percent=100*len(subset)/len(records),
            actors=sorted({r['actor'] for r in subset}),
            emotions=dict(Counter(r['emotion_code'] for r in subset)))
        assert len(stats[s]['emotions'])==8
    report=dict(files=len(records),speakers=len(actors),seed=42,search_iterations=10000,
        strategy='speaker groups 14/5/5; minimize label/channel imbalance; approximate ratios',
        splits=stats,sample_rates=dict(Counter(r['sample_rate'] for r in records)),
        channels=dict(Counter(r['channels'] for r in records)),subtypes=dict(Counter(r['subtype'] for r in records)),
        duration_min=min(r['duration_seconds'] for r in records),duration_max=max(r['duration_seconds'] for r in records),
        exact_duplicate_excess=len(records)-len({r['sha256'] for r in records}),
        decoded_duplicate_excess=len(records)-len({r['decoded_sha256'] for r in records}),
        silent_files=sum(r['silent'] for r in records),label_mismatches=errors,
        full_scale_files=sum(r['samples_at_full_scale']>0 for r in records),
        missing_spectrograms=[r['file_name'] for r in records if not (R/'data/spectrograms'/r['spectrogram_file_name']).is_file()])
    # Verify unchanged WAV bytes after audit.
    for r in records:assert hashlib.sha256((R/'data'/r['relative_path']).read_bytes()).hexdigest()==r['sha256']
    (O/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (O/'README.md').write_text('# Разбиение исходного RAVDESS по дикторам\n\nВсе записи одного актёра, включая речь и пение, принадлежат одной части. '
      'WAV не перемещались и не изменялись: CSV являются списками файлов. Доли приблизительны, поскольку 24 диктора неделимы. '
      'Выбрано 14/5/5 дикторов, seed 42; поиск баланса по классам и речи/пению, не по результатам модели.\n\n'
      'Синтетику создавать только из train; все производные наследуют split источника. '
      '200 файлов обогащения здесь не распределены и не использованы: связь их дикторов и исходников требует отдельной проверки. '
      'Аудит проверяет декодирование, метаданные, тишину, конечность отсчётов, хеши, метки и наличие спектрограмм. '
      'Это не прослушивание и не доказательство эмоциональной корректности. Полная шкала — индикатор для проверки, не диагноз клиппинга.\n\n'
      'Запуск: `python3 prepare_audio_splits.py`; зависимости numpy и scipy. Существующая папка не перезаписывается.\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
