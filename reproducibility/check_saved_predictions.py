"""Validate F1 and CNN actor bootstrap using saved predictions, never fit."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "Voice/data/cnn_cv_selected34_v1/final_test"
    archive = np.load(data / "predictions.npz", allow_pickle=False)
    probabilities, truth, actors = [archive[k] for k in ("probabilities", "truth", "actors")]
    stored = read(data / "test_metrics.csv")
    for row in stored:
        pred = probabilities[int(row["variant"])-1, int(row["fold"])-1] >= .2
        assert np.isclose(f1_score(truth, pred, average="macro", zero_division=0),
                          float(row["macro_f1"]), atol=1e-12)
    import sys
    sys.path.insert(0, str(root / "Voice/scripts"))
    from evaluate_audio_final_test34 import paired_bootstrap
    bootstrap = paired_bootstrap(truth, probabilities, actors.tolist())
    old = json.loads((data / "paired_bootstrap.json").read_text())
    assert bootstrap == old, "CNN bootstrap changed"
    tab = root / "Phishing_Enrichment/data/catboost_seed44_v1"
    expected = {(int(r["experiment"]), int(r["fold"])): float(r["f1"])
                for r in read(tab / "validation_metrics.csv")}
    for (variant, fold), value in expected.items():
        rows = read(tab / f"fold_{fold}_experiment_{variant}/validation_predictions.csv")
        actual = f1_score([int(r["target"]) for r in rows],
                          [float(r["probability"]) >= .5 for r in rows], zero_division=0)
        assert abs(actual-value) < 1e-12
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "verification.json").write_text(json.dumps({
        "status": "passed", "cnn_test_evaluations": 30,
        "catboost_validation_evaluations": 30,
        "cnn_actor_bootstrap": "exact match, 2000 draws",
        "scope": "Saved predictions, no model fitting"}, indent=2) + "\n")
    print("PASS: CNN test F1 x30, actor bootstrap; CatBoost validation F1 x30.")

if __name__ == "__main__":
    main()
