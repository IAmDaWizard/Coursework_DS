import os
from pathlib import Path
import csv, json
from collections import Counter
root=(Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice')
out=root/'data/annotation_agreement'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
mapping=read(root/'label_studio/blind_file_mapping.csv')
ref={r['original_file_name']:r['emotion_code_1']+'|'+r['emotion_code_2'] for r in mapping}
def ann(p):
    return {r['file_name']:r['ravdess_emotion_code'] for r in read(p)}
data={'source_reference':ref,
      'egor':ann((Path(os.environ.get('COURSEWORK_IMPORTS_DIR', Path(__file__).resolve().parents[2] / 'imports')) / 'labels_egor.csv')),
      'dan':ann((Path(os.environ.get('COURSEWORK_IMPORTS_DIR', Path(__file__).resolve().parents[2] / 'imports')) / 'labels_dan.csv'))}
codes={f'{i:02}' for i in range(1,9)}
def normalize(s):
    parts=s.split('|')
    return tuple(sorted(parts)) if len(parts)==2 and set(parts)<=codes else None
out.mkdir(exist_ok=False)
report=[]
for a,b in [('egor','dan'),('source_reference','egor'),('source_reference','dan')]:
    common=set(data[a])&set(data[b])
    pairs=[(normalize(data[a][k]),normalize(data[b][k])) for k in sorted(common)]
    pairs=[(x,y) for x,y in pairs if x is not None and y is not None]
    n=len(pairs); ca=Counter(x for x,y in pairs); cb=Counter(y for x,y in pairs)
    matches=sum(x==y for x,y in pairs)
    po=matches/n
    pe=sum(ca[k]*cb[k] for k in ca)/n**2
    report.append(dict(a=a,b=b,common=len(common),valid=n,excluded=len(common)-n,
        matches=matches,agreement=po,expected_agreement=pe,
        kappa=(po-pe)/(1-pe) if pe!=1 else None))
(out/'agreement.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
with (out/'reference_and_annotations.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['file_name',*data])
    w.writeheader()
    for k in sorted(set.union(*(set(d) for d in data.values()))):
        w.writerow(dict(file_name=k,**{name:d.get(k,'') for name,d in data.items()}))
lines=['# Согласованность разметки аудио','',
       'Сравниваются неупорядоченные пары кодов; повторы допустимы и сохраняются. Пустые и невалидные значения исключаются отдельно для каждой пары.',
       '', '| Сравнение | n | Совпадения | Согласие | Каппа |','|---|---:|---:|---:|---:|']
for r in report:
    lines.append(f"| {r['a']} — {r['b']} | {r['valid']} | {r['matches']} | {100*r['agreement']:.2f}% | {r['kappa']:.3f} |")
lines += ['', 'source_reference — исходные метки источников из blind_file_mapping.csv, использованные при сборке файлов. Это не подтверждённая независимая разметка третьего человека. Сравнения с ними показывают совпадение с заданными метками, а не согласованность трёх независимых аннотаторов.',
          'Для выполнения требования трёх аннотаторов нужна отдельная независимая версия третьего аннотатора. Временные границы по этим CSV не оценивались.']
(out/'codebook_section.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
