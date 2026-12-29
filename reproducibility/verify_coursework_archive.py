"""Read-only integrity checks for retained experiment inputs and outputs."""
import hashlib
import os
import json
from pathlib import Path

root = Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[1])).expanduser().resolve()
voice = root / 'Voice'
tab = root / 'Phishing_Enrichment'
cfg = json.loads((voice / 'data/cnn_cv_selected34_v1/config.json').read_text())
issues = []
documented = json.loads((root / 'reproducibility/portability_changes.json').read_text())
def check(path, expected):
    # Resolve historical absolute paths against the selected copy of the project.
    marker = '/Coursework/'
    if marker in str(path):
        path = root / str(path).split(marker, 1)[1]
    if not path.is_file():
        issues.append('MISSING ' + str(path)); return
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != expected:
        note = documented.get(path.relative_to(root).as_posix(), {})
        if note.get('historical_sha256') == expected and note.get('portable_sha256') == h:
            print('DOCUMENTED PATH-ONLY CHANGE', path.relative_to(root))
        else:
            issues.append('HASH ' + str(path))

check(voice / 'scripts/cnn_cv_selected34.py', cfg['script_sha256'])
for name, h in cfg['dependencies'].items(): check(voice / 'scripts' / name, h)
for name, h in cfg['plans'].items(): check(voice / 'data/experiment_plans' / name, h)
for folder in (voice / 'data/cnn_cv_selected34_v1', tab / 'data/catboost_seed44_v1'):
    runs = list(folder.glob('fold_*_experiment_*'))
    required = ('metrics.json','model.pt','inner_history.json') if folder.name.startswith('cnn') else ('validation_metrics.json','test_metrics.json','model.cbm','history.csv')
    complete = sum(all((p/n).is_file() for n in required) for p in runs)
    print(folder.name, 'runs', len(runs), 'complete', complete)
    if len(runs) != 30: issues.append('RUN COUNT ' + str(folder))
    if complete != 30: issues.append('INCOMPLETE ' + str(folder))
for name in ('audio', 'spectrograms'):
    folder = voice / 'data/qwen_3000' / name
    count = sum(p.is_file() for p in folder.rglob('*'))
    print('Qwen', name, count)
    if count != 3000: issues.append('COUNT ' + str(folder))
for path, h in json.loads((root/'final_comparison_slide14/source_hashes.json').read_text()).items():
    check(Path(path), h)
settings = json.loads((tab/'data/training_plan_v3/results/settings.json').read_text())
for path, h in settings['sha256'].items(): check(tab/path, h)
print('Issues:', len(issues))
for issue in issues: print(issue)
raise SystemExit(bool(issues))
