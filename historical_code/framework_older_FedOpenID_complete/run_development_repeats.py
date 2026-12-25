"""Paired development-only comparison across predeclared random seeds."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--scenario',choices=['balanced','noniid_drift'],default='balanced');p.add_argument('--rounds',type=int,default=8);p.add_argument('--steps',type=int,default=15);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or len(a.seeds)<2: p.error('Use at least two distinct seeds')
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True);script=Path(__file__).with_name('train_federated.py');rows=[]
    for seed in a.seeds:
        for mode in ['softmax','prototype']:
            target=dest/f'seed_{seed}_{mode}'; print(f'Running seed {seed}, {mode}',flush=True)
            cmd=[sys.executable,str(script),'--data',a.data,'--manifest',a.manifest,'--prepared-dev',a.cache,'--out',str(target),'--development','--scenario',a.scenario,'--seed',str(seed),'--rounds',str(a.rounds),'--steps',str(a.steps),'--score-mode',mode]
            result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',errors='replace');target.mkdir(parents=True,exist_ok=True);(target/'execution.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf8')
            if result.returncode: raise RuntimeError(f'Run failed: {target}; see execution.log')
            m=json.loads((target/'metrics.json').read_text(encoding='utf8'))
            rows.append({'seed':seed,'method':mode,**{k:m[k] for k in ['known_accuracy','known_rejection_rate','unknown_recall','unknown_auroc']}})
    for seed in a.seeds:
        left=np.load(dest/f'seed_{seed}_softmax'/'model.npz'); right=np.load(dest/f'seed_{seed}_prototype'/'model.npz')
        if any(not np.array_equal(left[f'arr_{i}'],right[f'arr_{i}']) for i in range(4)): raise AssertionError(f'Unpaired trained models for seed {seed}')
    df=pd.DataFrame(rows);df.to_csv(dest/'per_seed.csv',index=False)
    metrics=['known_accuracy','known_rejection_rate','unknown_recall','unknown_auroc'];summary=df.groupby('method')[metrics].agg(['mean','std']);summary.to_csv(dest/'summary.csv')
    diff=df.pivot(index='seed',columns='method',values=metrics); differences=pd.DataFrame({metric:diff[metric]['prototype']-diff[metric]['softmax'] for metric in metrics});differences.to_csv(dest/'paired_differences.csv')
    info={'seeds':a.seeds,'rounds':a.rounds,'steps':a.steps,'evaluation':'development only; known validation is reused for client quality','fixed_file_split':True,'scenario':a.scenario,'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'limitations':'Seeds change simulated clients, initialization and sampling, not source file split. Unknown family BruteForce was previously examined.'}
    (dest/'experiment.json').write_text(json.dumps(info,indent=2),encoding='utf8');print(summary.to_string())
if __name__=='__main__': main()
