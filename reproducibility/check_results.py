"""Recompute summary metrics from saved evaluations without fitting models."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    output = []
    cases = [
        ("audio", "Voice/data/cnn_cv_selected34_v1/fold_metrics.csv",
         "Voice/data/cnn_cv_selected34_v1/final_test/test_metrics.csv", "variant", "macro_f1"),
        ("tabular", "Phishing_Enrichment/data/catboost_seed44_v1/validation_metrics.csv",
         "Phishing_Enrichment/data/catboost_seed44_v1/test_metrics.csv", "experiment", "f1"),
    ]
    expected = {(r["dataset"], int(r["variant"])): r for r in
                read(root / "final_comparison_slide14/comparison.csv")}
    inputs = {}
    for kind, cv, test, key, metric in cases:
        cvrows, testrows = read(root / cv), read(root / test)
        for path in (cv, test):
            inputs[path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
        assert len(cvrows) == len(testrows) == 30
        assert len({(r[key], r["fold"]) for r in cvrows}) == 30
        assert len({(r[key], r["fold"]) for r in testrows}) == 30
        for v in range(1, 7):
            c = [float(r[metric]) for r in cvrows if int(r[key]) == v]
            t = [float(r[metric]) for r in testrows if int(r[key]) == v]
            assert len(c) == len(t) == 5
            row = dict(dataset=kind, variant=v, cv_f1_mean=statistics.mean(c),
                       cv_f1_sd=statistics.stdev(c), test_f1_mean=statistics.mean(t),
                       test_f1_sd=statistics.stdev(t))
            for name in ("cv_f1_mean", "cv_f1_sd", "test_f1_mean", "test_f1_sd"):
                assert math.isclose(row[name], float(expected[kind, v][name]), abs_tol=1e-12), (kind,v,name)
            output.append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "recalculated.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    (args.out / "verification.json").write_text(json.dumps({
        "status": "passed", "rows": len(output), "values_checked": len(output)*4,
        "scope": "Saved evaluation metrics to summaries; no model fitting or fresh inference.",
        "input_sha256": inputs}, indent=2) + "\n", encoding="utf-8")
    print("PASS: 12 variants, 48 summary values; no fitting.")

if __name__ == "__main__":
    main()
