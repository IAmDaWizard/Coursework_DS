"""Evaluate saved trees on train; pair with logged validation loss. No refit."""
import csv
import json
from pathlib import Path
from statistics import mean

import pandas as pd
from catboost import CatBoostClassifier, Pool
from train_tabular_seed44 import OUT, OLD, ROOT, digest, inputs, settings, xy

DEST = OUT / 'learning_curves/postfit'

def draw(variant, curves):
    w,h,l,r,t,b = 850,470,75,820,40,395
    ymax = max(.7, max(max(max(a),max(v)) for a,v in curves)) * 1.05
    X = lambda n: l+(r-l)*(n-1)/485
    Y = lambda v: b-(b-t)*v/ymax
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="Arial, sans-serif" fill="#222" font-size="13">',
         f'<text x="{l}" y="24" font-size="18">CatBoost — вариант {variant}: Log Loss</text>']
    for j in range(8):
        v=ymax*j/7; yy=Y(v)
        s.extend([f'<path d="M {l} {yy:.2f} H {r}" stroke="#ddd"/>',
                  f'<text x="{l-9}" y="{yy+4:.2f}" text-anchor="end">{v:.2f}</text>'])
    for n in [1,100,200,300,400,486]:
        s.append(f'<text x="{X(n):.2f}" y="{b+19}" text-anchor="middle">{n}</text>')
    s.append(f'<path d="M {l} {t} V {b} H {r}" fill="none" stroke="#444"/>')
    for j,(color,dash) in enumerate([('#2878b5','5 4'),('#d66b22','none')]):
        def line(values,width,opacity):
            pts=' '.join(f'{X(i):.2f},{Y(v):.2f}' for i,v in enumerate(values,1))
            return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" opacity="{opacity}" stroke-dasharray="{dash}"/>'
        for curve in curves: s.append(line(curve[j],1,.28))
        s.append(line([mean(v) for v in zip(*(c[j] for c in curves))],2.8,1))
    s.extend([f'<text x="{(l+r)/2}" y="420" text-anchor="middle">Итерации (деревья)</text>',
              '<path d="M 230 445 h 25" stroke="#2878b5" stroke-width="2" stroke-dasharray="5 4"/>',
              '<text x="261" y="449">Train (после обучения)</text>',
              '<path d="M 490 445 h 25" stroke="#d66b22" stroke-width="2"/>',
              '<text x="521" y="449">Validation</text>', '</g></svg>'])
    (DEST/f'variant_{variant}.svg').write_text(''.join(s),encoding='utf-8')

def main():
    old=json.loads(OLD.read_text())
    assert all(digest(ROOT/p)==h for p,h in old['sha256'].items()), 'Input data changed'
    DEST.mkdir(exist_ok=False)
    cols,_=settings(); rows=[]; finals=[]; by_variant={v:[] for v in range(1,7)}
    for fold in range(1,6):
        for variant in range(1,7):
            paths,_=inputs(fold,variant)
            frame=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
            x,y=xy(frame,cols)
            folder=OUT/f'fold_{fold}_experiment_{variant}'
            model=CatBoostClassifier(); model.load_model(str(folder/'model.cbm'))
            pool=Pool(x,label=y,cat_features=cols)
            train=model.eval_metrics(pool,['Logloss'],eval_period=1,thread_count=4)['Logloss']
            with (folder/'history.csv').open(newline='') as f:
                val=[float(r['Logloss']) for r in csv.DictReader(f)]
            assert len(train)==len(val)==486
            rows.extend((variant,fold,i,a,b) for i,(a,b) in enumerate(zip(train,val),1))
            finals.append(dict(experiment=variant,fold=fold,train_logloss=train[-1],validation_logloss=val[-1]))
            by_variant[variant].append((train,val))
            print(f'Loss: fold {fold}/5 variant {variant}/6',flush=True)
    with (DEST/'curves.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['experiment','fold','trees','train_logloss_postfit','validation_logloss']); w.writerows(rows)
    with (DEST/'final_loss.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=finals[0].keys()); w.writeheader(); w.writerows(finals)
    for variant,curves in by_variant.items(): draw(variant,curves)
    (DEST/'README.txt').write_text('Train loss: post-fit evaluation of saved trees on training data. '
        'Validation loss: original training log. Thin lines: folds; thick lines: mean. '
        'No test data or retraining.\n',encoding='utf-8')

if __name__=='__main__': main()
