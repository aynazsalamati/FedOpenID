"""Development-only unknownness score comparison for an existing fitted model."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from train_federated import load, forward


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--run',required=True);a=p.parse_args()
    run=Path(a.run); config=json.loads((run/'config.json').read_text(encoding='utf8')); metrics=json.loads((run/'metrics.json').read_text(encoding='utf8'))
    if config.get('scenario','balanced') != 'balanced': raise ValueError('Score comparison only supports balanced assignment')
    if not config.get('development') or not metrics.get('evaluation','').startswith('development'): raise ValueError('Requires a development run')
    if Path(a.manifest).resolve()!=Path(config['manifest']).resolve(): raise ValueError('Manifest differs from training run')
    data,features=load(Path(a.data),Path(a.manifest),True)
    data=data[data['_split'].isin(['train','val','cal','dev_unknown'])].copy().reset_index(drop=True)
    if features!=metrics['features']: raise ValueError('Feature list differs from training run')
    model=np.load(run/'model.npz'); weights=[model[f'arr_{i}'] for i in range(4)]
    raw=data[features].to_numpy(dtype=float); raw=np.where(np.isnan(raw),model['imputer'],raw); X=(raw-model['mean'])/model['scale']
    known=metrics['known_classes']; y=data['_family'].map({name:i for i,name in enumerate(known)}).fillna(-1).to_numpy(dtype=int)
    # Reproduce the original client assignment before any subsequent RNG draws.
    rng=np.random.default_rng(config['seed']); evaluation_rng=np.random.default_rng(config['seed']+1000003); clients=np.empty(len(data),dtype=int)
    for _,g in data[data['_split'].isin(['train','val','cal'])].groupby(['_split','_family']):
        ix=rng.permutation(g.index.to_numpy()); clients[ix]=np.arange(len(ix))%config['clients']
    for role in ('dev_unknown','test'):
        ix=np.flatnonzero(data['_split'].eq(role).to_numpy())
        if len(ix): clients[ix]=evaluation_rng.integers(0,config['clients'],size=len(ix))
    h,prob=forward(weights,X); logits=h@weights[2]+weights[3]
    mask=data['_split'].eq('train').to_numpy()
    # Pooled simulation only: diagonal within-class scale and class prototypes use training data alone.
    prototypes=np.stack([h[mask & (y==c)].mean(0) for c in range(len(known))])
    residual=h[mask]-prototypes[y[mask]]; variance=np.maximum(np.mean(residual**2,axis=0),1e-4)
    distances=np.min(np.sum((h[:,None,:]-prototypes[None,:,:])**2/variance,axis=2),axis=1)
    mx=logits.max(axis=1); energy=-(mx+np.log(np.exp(logits-mx[:,None]).sum(axis=1)))
    methods={'max_softmax':1-prob.max(axis=1),'energy':energy,'diagonal_prototype_distance':distances}
    ev=data['_split'].isin(['val','dev_unknown']).to_numpy(); truth=(y[ev]<0); outputs=[]; detail=[]
    for name,scores in methods.items():
        thresholds=[]
        for k in range(config['clients']):
            s=np.sort(scores[data['_split'].eq('cal').to_numpy() & (clients==k)])
            if not len(s): raise ValueError('Empty calibration set')
            thresholds.append(float(s[int(np.ceil((1-config['rho'])*len(s)))-1]))
        chosen=scores[ev]; reject=chosen>np.array(thresholds)[clients[ev]]
        outputs.append({'method':name,'unknown_auroc':float(roc_auc_score(truth,chosen)),'unknown_recall':float(reject[truth].mean()),'known_rejection_rate':float(reject[~truth].mean()),'thresholds':thresholds})
        for k in range(config['clients']):
            cal=scores[data['_split'].eq('cal').to_numpy() & (clients==k)]
            detail.append({'method':name,'client':k,'threshold':thresholds[k],'calibration_rejection_rate':float((cal>thresholds[k]).mean())})
    (run/'score_comparison.json').write_text(json.dumps(outputs,indent=2),encoding='utf8');pd.DataFrame(detail).to_csv(run/'score_calibration.csv',index=False)
    print(json.dumps(outputs,indent=2))
if __name__=='__main__': main()
