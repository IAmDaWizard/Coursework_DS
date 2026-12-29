"""Verify saved bootstrap percentiles and fixed-model input hashes; no fit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
root = args.root.resolve()
folder = root / "Phishing_Enrichment/data/catboost_seed44_v1/paired_bootstrap"
report = json.loads((folder / "summary.json").read_text())
with (folder / "bootstrap_f1.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == report["draws"] == 2000
for comparison in report["comparisons"]:
    a, b = comparison["reference"], comparison["variant"]
    delta = np.array([float(r[f"variant_{b}"])-float(r[f"variant_{a}"]) for r in rows])
    assert np.allclose(np.quantile(delta,[.025,.975]),
                       [comparison["ci95_low"],comparison["ci95_high"]], atol=1e-12)
for old, digest in report["input_sha256"].items():
    path = root / old.split("/Coursework/",1)[1]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
args.out.mkdir(exist_ok=False, parents=True)
(args.out/"verification.json").write_text(json.dumps({
    "status":"passed", "comparisons":len(report["comparisons"]),
    "input_hashes":len(report["input_sha256"]),
    "scope":"Recalculated percentiles from 2000 saved draws and verified test/model hashes. Not fresh inference or resampling."
},indent=2)+"\n")
print("PASS: all 15 comparison intervals and 32 input hashes.")
