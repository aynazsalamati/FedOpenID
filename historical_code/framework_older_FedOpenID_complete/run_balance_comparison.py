import subprocess,sys,json
from pathlib import Path
import pandas as pd
root=Path('fedopenid/fedopenid_framework'); out=root/'runs/balance_comparison';out.mkdir(parents=True,exist_ok=True);rows=[]
for seed in (42,43,44):
 for balance in (False,True):
  run=out/f'{seed}_{"balanced" if balance else "base"}'
  cmd=[sys.executable,str(root/'train_federated.py'),'--data','fedopenid/fedopenid_baseline_code/data/ciciot2023','--manifest',str(root/'splits/file_pilot/manifest.csv'),'--prepared-dev',str(root/'cache/file_development'),'--out',str(run),'--development','--scenario','noniid_drift','--score-mode','prototype','--rounds','8','--steps','15','--seed',str(seed)]
  if balance:cmd+=['--class-balance']
  print(seed,balance,flush=True);subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
  m=json.loads((run/'metrics.json').read_text());rows.append({'seed':seed,'balance':balance,**{k:m[k] for k in ('known_accuracy','known_macro_f1_before_rejection','benign_alert_rate','known_rejection_rate','unknown_recall','unknown_auroc')}})
df=pd.DataFrame(rows);df.to_csv(out/'per_seed.csv',index=False);df.groupby('balance').agg(['mean','std']).to_csv(out/'summary.csv');print(df.to_string(index=False))
