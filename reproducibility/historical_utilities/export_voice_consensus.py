import os
import csv
from pathlib import Path
root=(Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice/data')
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
rows=read(root/'labels.csv')
decisions={r['file_name']:r['emotion_code'] for r in read(root/'annotation_agreement/consensus_labels.csv')}
assert len(decisions)==200 and set(decisions)<=set(r['file_name'] for r in rows)
for r in rows:
    if r['file_name'] in decisions: r['emotion_code']=decisions[r['file_name']]
with (root/'labels_consensus.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('Exported',len(rows),'rows with',len(decisions),'consensus labels')
