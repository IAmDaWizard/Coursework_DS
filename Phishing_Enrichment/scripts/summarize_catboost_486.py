from pathlib import Path
import sys, platform, json, hashlib
import numpy as np, pandas as pd, catboost, sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent.parent
out = root/'data/training_plan_v3/results'
for variant in range(1, 7):
    for fold in range(1, 6):
        r = pd.read_csv(out/f'fold_{fold}_experiment_{variant}/roc.csv')
        plt.plot(r.fpr, r.tpr, alpha=.45, label=f'Fold {fold}')
    plt.plot([0,1],[0,1],'k--'); plt.title(f'Variant {variant} — validation ROC'); plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend()
    plt.savefig(out/f'roc_variant_{variant}.png',dpi=150); plt.close()
env = dict(python=sys.version, platform=platform.platform(), catboost=catboost.__version__, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, matplotlib=matplotlib.__version__, scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(__file__).with_name('train_tabular_486.py')]})
(out/'environment.json').write_text(json.dumps(env, indent=2)+'\n')
