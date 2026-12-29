"""Paired feature-vector-cluster bootstrap on the saved CatBoost held-out test.

No training. Each replicate resamples complete identical-feature groups,
retaining all their rows and labels. F1 is averaged over five fixed models.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    data = args.root / "data"
    models = data / "catboost_seed44_v1"
    test_path = data / "training_ready_v2/heldout_test.csv"
    protocol = json.loads((models / "protocol.json").read_text())
    cols = protocol["features"]
    test = pd.read_csv(test_path)
    x = test[cols].astype(str)
    y = (test.Result == -1).to_numpy()
    # Exact feature vectors, not domains: domain IDs are unavailable.
    group, unique = pd.factorize(pd.MultiIndex.from_frame(x), sort=True)
    n = len(unique)
    counts = np.zeros((n, 6, 5, 3), dtype=np.int64)
    hashes = {}
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    hashes[str(test_path)] = digest(test_path)
    hashes[str(models / "protocol.json")] = digest(models / "protocol.json")
    for variant in range(1, 7):
        for fold in range(1, 6):
            path = models / f"fold_{fold}_experiment_{variant}/model.cbm"
            hashes[str(path)] = digest(path)
            model = CatBoostClassifier()
            model.load_model(str(path))
            pred = model.predict_proba(x, thread_count=1)[:, 1] >= 0.5
            for j, mask in enumerate((pred & y, pred & ~y, ~pred & y)):
                counts[:, variant-1, fold-1, j] = np.bincount(group[mask], minlength=n)
    def f1(c):
        tp, fp, fn = np.moveaxis(c, -1, 0)
        den = 2*tp + fp + fn
        return np.divide(2*tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0)

    point = f1(counts.sum(axis=0)).mean(axis=1)
    expected = pd.read_csv(models / "test_metrics.csv").groupby("experiment").f1.mean()
    if not np.allclose(point, expected.loc[list(range(1, 7))], atol=1e-8):
        raise ValueError("Recomputed F1 does not match saved test metrics")
    rng = np.random.default_rng(42)
    draws = np.empty((2000, 6))
    flat = counts.reshape(n, -1)
    with threadpool_limits(limits=1):
        for start in range(0, len(draws), 100):
            # Multinomial multiplicities are equivalent to drawing n groups
            # independently with replacement; use the same draw for all models.
            weights = rng.multinomial(n, np.full(n, 1/n), size=100)
            sampled = (weights @ flat).reshape(100, 6, 5, 3)
            if not np.isfinite(sampled).all():
                raise ValueError("Non-finite bootstrap counts")
            draws[start:start+100] = f1(sampled).mean(axis=2)
    if not np.isfinite(draws).all():
        raise ValueError("Non-finite bootstrap F1")
    rows = []
    for ref, var in itertools.combinations(range(6), 2):
        delta = draws[:, var] - draws[:, ref]
        lo, hi = np.quantile(delta, [0.025, 0.975])
        rows.append(dict(reference=ref+1, variant=var+1, delta_f1=float(point[var]-point[ref]),
                         ci95_low=float(lo), ci95_high=float(hi)))
    pd.DataFrame(rows).to_csv(args.out / "comparisons.csv", index=False)
    pd.DataFrame(draws, columns=[f"variant_{i}" for i in range(1, 7)]).to_csv(
        args.out / "bootstrap_f1.csv", index=False)
    result = dict(method="Paired percentile bootstrap of exact feature-vector groups; mean F1 across 5 fixed models",
                  draws=2000, seed=42, test_rows=len(test), groups=n, threshold=0.5,
                  positive_class=-1, point_f1=point.tolist(), comparisons=rows,
                  limitation="Feature groups are not verified independent domains. Intervals are exploratory, "
                             "conditional on fixed models; no training uncertainty. Test was previously inspected.",
                  input_sha256=hashes)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("test_rows", "groups", "point_f1", "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
