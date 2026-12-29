"""Plot the saved seed-44 CatBoost results without training or tuning."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent.parent / 'data/catboost_seed44_v1'
OUT = DATA / 'plots'

def main():
    OUT.mkdir(exist_ok=False)
    for split in ('validation','test'):
        fig, axes = plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
        for v,ax in enumerate(axes.flat,1):
            for fold in range(1,6):
                r = pd.read_csv(DATA/f'fold_{fold}_experiment_{v}'/f'{split}_roc.csv')
                ax.plot(r.fpr,r.tpr,alpha=.75,label=f'Fold {fold}')
            ax.plot([0,1],[0,1],'k--',linewidth=.8); ax.set_title(f'Вариант {v}')
            ax.set(xlabel='FPR',ylabel='TPR'); ax.grid(alpha=.2)
        axes.flat[-1].legend(fontsize=8)
        fig.suptitle(f'ROC — {split}, seed 44'); fig.tight_layout()
        fig.savefig(OUT/f'roc_{split}.png',dpi=160); plt.close(fig)
    noise = pd.read_csv(DATA/'noise_fold_means.csv')
    fig,ax = plt.subplots(figsize=(8,5))
    for v,group in noise.groupby('experiment'):
        g=group.groupby('rate').f1.mean(); ax.plot(g.index*100,g.values,marker='o',label=f'Вариант {v}')
    ax.set(title='Устойчивость на validation',xlabel='Уровень шума, %',ylabel='Средний F1')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'noise_f1.png',dpi=160); plt.close(fig)
    val = pd.read_csv(DATA/'validation_metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,col,scale,title in zip(axes,['seconds','peak_rss_bytes'],[1,1024**2],['Время обучения, с','Пиковый RSS, MiB']):
        for v,g in val.groupby('experiment'):
            ax.scatter([v]*len(g),g[col]/scale,label=str(v))
        ax.set(xticks=range(1,7),xlabel='Вариант',ylabel=title); ax.grid(alpha=.25)
    fig.suptitle('Каждая точка — отдельный фолд'); fig.tight_layout()
    fig.savefig(OUT/'resources.png',dpi=160); plt.close(fig)

if __name__ == '__main__': main()
