"""Construct a reproducible file-disjoint exploratory manifest from an existing manifest."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=31); a=p.parse_args()
    m=pd.read_csv(a.input); required={'_source','_row','_family','_split'}
    if not required.issubset(m.columns): raise ValueError('Missing manifest columns')
    if m.groupby('_source')['_family'].nunique().max()!=1: raise ValueError('A source contains multiple families; explicit grouped assignment required')
    rng=np.random.default_rng(a.seed); assignments={}
    for family,g in m.groupby('_family',sort=True):
        files=np.array(sorted(g['_source'].unique()),dtype=object); rng.shuffle(files)
        if family=='BruteForce':
            for f in files: assignments[f]='dev_unknown'
        elif family in {'Web','Spoofing'}:
            for f in files: assignments[f]='test'
        else:
            if len(files)<4: raise ValueError(f'{family}: at least four files required')
            # Guarantee one file per role; distribute remaining files 60/15/10/15.
            counts=[1,1,1,1]
            for i in range(len(files)-4):
                desired=np.array([.6,.15,.1,.15])*(i+5)-np.array(counts)
                counts[int(np.argmax(desired))]+=1
            offset=0
            for role,n in zip(('train','val','cal','test'),counts):
                for f in files[offset:offset+n]: assignments[f]=role
                offset+=n
    m['_split']=m['_source'].map(assignments)
    if m['_split'].isna().any() or m.groupby('_source')['_split'].nunique().max()!=1: raise AssertionError('Invalid source assignment')
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    m.to_csv(dest/'manifest.csv',index=False)
    m.groupby(['_split','_family']).size().rename('rows').reset_index().to_csv(dest/'counts.csv',index=False)
    pd.DataFrame([{'source':f,'split':s} for f,s in sorted(assignments.items())]).to_csv(dest/'file_assignments.csv',index=False)
    (dest/'protocol.json').write_text(json.dumps({'seed':a.seed,'input':a.input,'development_unknown':['BruteForce'],'test_unknown':['Web','Spoofing'],'warning':'Files may share capture sessions; sampled source manifest is not a full dataset, nor a chronological split.'},indent=2),encoding='utf8')
    print(pd.read_csv(dest/'counts.csv').to_string(index=False))
if __name__=='__main__': main()
