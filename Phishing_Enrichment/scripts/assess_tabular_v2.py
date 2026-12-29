"""Exploratory train-vs-synthetic diagnostics; never reads held-out test."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, mannwhitneyu
from sklearn.manifold import TSNE
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent.parent/'data/training_ready_v2'


def main():
    cols = json.loads((BASE/'protocol.json').read_text())['features']
    out = BASE/'quality'
    out.mkdir(exist_ok=True)
    records = []
    for fold in range(1,6):
        a = pd.read_csv(BASE/f'fold_{fold}/train.csv')
        b = pd.read_csv(BASE/f'fold_{fold}/synthetic.csv')
        for label in (-1,1):
            real, synth = a[a.Result == label], b[b.Result == label]
            for col in cols:
                levels = sorted(set(real[col]) | set(synth[col]))
                counts = np.array([[int((d[col] == v).sum()) for v in levels]
                                   for d in (real, synth)])
                tvd = .5 * np.abs(counts[0]/counts[0].sum()-counts[1]/counts[1].sum()).sum()
                chi, p = (0., 1.) if len(levels) < 2 else chi2_contingency(counts, correction=False)[:2]
                # Numeric-code tests are provided only for comparison with the lecture.
                # Their p-values are not valid independent-sample evidence for generated data.
                ks = ks_2samp(real[col], synth[col])
                mw = mannwhitneyu(real[col], synth[col], alternative='two-sided')
                records.append(dict(fold=fold, label=label, feature=col, tvd=tvd,
                    chi2=chi, chi2_p_exploratory=p, ks_D_code_order=ks.statistic,
                    ks_p_exploratory=ks.pvalue, mann_whitney_U_code_order=mw.statistic,
                    mann_whitney_p_exploratory=mw.pvalue))
    metrics = pd.DataFrame(records)
    metrics.to_csv(out/'feature_metrics.csv', index=False)
    metrics.groupby(['fold','label'])[['tvd','ks_D_code_order']].mean().to_csv(out/'summary.csv')
    a = pd.read_csv(BASE/'fold_1/train.csv')
    b = pd.read_csv(BASE/'fold_1/synthetic.csv')
    samples = []
    for name, data in [('real',a), ('synthetic',b)]:
        for label in (-1,1):
            samples.append(data[data.Result == label].sample(n=400, random_state=42)
                           .assign(source=name))
    sample = pd.concat(samples, ignore_index=True)
    x = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit_transform(sample[cols])
    xy = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto',
              random_state=42, n_jobs=2).fit_transform(x)
    fig, ax = plt.subplots(figsize=(8,6))
    for (source,label), g in sample.groupby(['source','Result']):
        ax.scatter(xy[g.index,0], xy[g.index,1], s=9, alpha=.55, label=f'{source}, class {label}')
    ax.set_title('Fold 1: t-SNE, one-hot features (seed 42)')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'tsne_fold1.png', dpi=150); plt.close(fig)
    (out/'README.md').write_text(
        'TVD по категориальным признакам — основной описательный показатель (0 лучше). '
        'χ², KS и Манна–Уитни приведены как диагностика. Числовой порядок категорий условен; '
        'p не доказывают эквивалентность: синтетика зависит от train, строки повторяются, '
        'есть множественные сравнения. t-SNE — иллюстрация, не критерий приёмки. '
        'Использованы только train и синтетика первого/соответствующего фолда.\n', encoding='utf-8')
    print('Quality diagnostics:', out, flush=True)


if __name__ == '__main__':
    main()
