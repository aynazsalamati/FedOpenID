"""Development-only ablation of training components using prototype scoring."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--scenario',choices=['balanced','noniid_drift'],default='balanced');p.add_argument('--rounds',type=int,default=8);p.add_argument('--steps',type=int,default=15);p.add_argument('--weighting-only', action='store_true'); p.add_argument('--class-balance', action='store_true'); a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or len(a.seeds)<2: p.error('At least two distinct seeds required')
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True);script=Path(__file__).with_name('train_federated.py');rows=[]
    variants=['full','no-consistency','sample-count'] if a.weighting_only else ['full','no-consistency','no-quality','no-shift','fedavg']
    for seed in a.seeds:
        for variant in variants:
            target=dest/f'seed_{seed}_{variant}';print(f'Running seed {seed}, {variant}',flush=True)
            cmd=[sys.executable,str(script),'--data',a.data,'--manifest',a.manifest,'--prepared-dev',a.cache,'--out',str(target),'--development','--seed',str(seed),'--rounds',str(a.rounds),'--steps',str(a.steps),'--score-mode','prototype','--scenario',a.scenario,'--ablation',variant]
            if a.class_balance: cmd.append('--class-balance')
            result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',errors='replace');target.mkdir(parents=True,exist_ok=True);(target/'execution.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf8')
            if result.returncode: raise RuntimeError(f'Run failed: {target}; inspect execution.log')
            m=json.loads((target/'metrics.json').read_text(encoding='utf8'));rows.append({'seed':seed,'variant':variant,**{k:m[k] for k in ['known_accuracy','known_rejection_rate','unknown_recall','unknown_auroc']}})
    df=pd.DataFrame(rows);df.to_csv(dest/'per_seed.csv',index=False)
    metrics=['known_accuracy','known_rejection_rate','unknown_recall','unknown_auroc'];df.groupby('variant')[metrics].agg(['mean','std']).to_csv(dest/'summary.csv')
    paired=[]
    for seed in a.seeds:
        base=df[(df.seed==seed)&(df.variant=='full')].iloc[0]
        for variant in variants[1:]:
            entry=df[(df.seed==seed)&(df.variant==variant)].iloc[0]
            paired.append({'seed':seed,'variant':variant,**{m:float(entry[m]-base[m]) for m in metrics}})
    pd.DataFrame(paired).to_csv(dest/'paired_differences.csv',index=False)
    info={'seeds':a.seeds,'rounds':a.rounds,'steps':a.steps,'scoring':'prototype','scenario':a.scenario,'variants':variants,'file_split_fixed':True,'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'limitations':'Development only; known validation used for quality; seeds vary simulation, not capture or source-file split. FedAvg changes weights, clipping and recency together.'}
    (dest/'experiment.json').write_text(json.dumps(info,indent=2),encoding='utf8');print(df.groupby('variant')[metrics].agg(['mean','std']).to_string())
if __name__=='__main__': main()

