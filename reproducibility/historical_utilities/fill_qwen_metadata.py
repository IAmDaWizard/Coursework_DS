import os
from pathlib import Path
import csv, shutil
p = (Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice/data/qwen_synthetic')
f = p/'labels.csv'
backup = p/'labels_before_metadata_fill.csv'
if backup.exists():
    raise FileExistsError(backup)
with f.open(encoding='utf-8', newline='') as src:
    reader = csv.DictReader(src)
    fields = reader.fieldnames
    rows = list(reader)
defaults = {'model':'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice',
            'speaker':'aiden', 'crossfade_seconds':'0.35'}
for key, value in defaults.items():
    if any(r.get(key) and r[key] != value for r in rows):
        raise ValueError('Conflicting metadata: ' + key)
for r in rows:
    for key, value in defaults.items():
        if not r.get(key):
            r[key] = value
    if not r.get('text_source'):
        r['text_source'] = 'generation_prompt'
shutil.copy2(f, backup)
tmp = p/'labels_metadata.tmp'
with tmp.open('x', encoding='utf-8', newline='') as dst:
    w = csv.DictWriter(dst, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
tmp.replace(f)
print({k:sum(not r.get(k) for r in rows) for k in fields})
