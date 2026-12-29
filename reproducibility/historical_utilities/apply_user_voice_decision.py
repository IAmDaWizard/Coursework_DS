import os
import csv, re, shutil, tempfile, os
from pathlib import Path

folder=(Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[2])) / 'Voice/data/annotation_agreement')
path=folder/'consensus_proposals.csv'
backup=folder/'consensus_proposals_before_user_decision.csv'
with path.open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
pending=[r for r in rows if r['status']=='needs_adjudication']
if len(rows)!=200 or len(pending)!=43: raise ValueError('Unexpected row counts')
for r in pending:
    if not re.fullmatch(r'0[1-8]\|0[1-8]',r['dubchak']): raise ValueError('Invalid user vote: '+r['file_name'])
if backup.exists(): raise FileExistsError(backup)
shutil.copy2(path,backup)
for r in pending:
    r['consensus']=r['dubchak']
    r['status']='resolved_by_user_preference'
    r['review_note']='При расхождении выбрана метка Дубчака А.А. по решению пользователя; не решение большинства.'
    r['decision_basis']='user_selected_dubchak_on_disagreement'
    r['review_confirmed']=r['dubchak']
with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8-sig',newline='',dir=folder,delete=False) as f:
    tmp=f.name; w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
os.replace(tmp,path)
print(f'Updated {len(pending)} rows; {len(rows)} total. Backup: {backup}')
