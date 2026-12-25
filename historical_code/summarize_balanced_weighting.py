from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
runs=root/'development_results_v3/weighting_balanced_sampling'
df=pd.read_csv(runs/'per_seed.csv')
variants={'full':'Adaptive','no-consistency':'Adaptive without direction','sample-count':'Sample count'}
fields=['known_accuracy','known_rejection_rate','unknown_recall','unknown_auroc']
assert len(df)==30 and set(df.variant)==set(variants)
for seed in range(42,52):
    base=runs/f'seed_{seed}_sample-count'
    anchor=pd.read_csv(base/'predictions.csv')[['_source','_row','_family','_client']]
    for variant in variants:
        run=runs/f'seed_{seed}_{variant}'
        pred=pd.read_csv(run/'predictions.csv')
        pd.testing.assert_frame_equal(anchor,pred[anchor.columns])
        assert not pred._family.isin(['Web','Spoofing']).any()
        assert (run/'preprocessing_initial_rows.csv').read_bytes()==(base/'preprocessing_initial_rows.csv').read_bytes()
        rounds=pd.read_csv(run/'rounds.csv')
        np.testing.assert_allclose(rounds.groupby('round').weight.sum(),1)
        if variant=='sample-count':
            np.testing.assert_allclose(rounds.weight,rounds['n']/rounds.groupby('round')['n'].transform('sum'))
        mask=pred._family.eq('BruteForce')
        accepted=pred.predicted_known.eq('Benign') & ~pred.rejected
        df.loc[(df.seed==seed)&(df.variant==variant),'unknown_accepted_benign']=accepted[mask].mean()
        df.loc[(df.seed==seed)&(df.variant==variant),'benign_alert']=1-accepted[pred._family.eq('Benign')].mean()
        df.loc[(df.seed==seed)&(df.variant==variant),'weight_tv']=((rounds.weight-rounds.sample_weight).abs().groupby(rounds['round']).sum()/2).mean()
        with np.load(run/'model.npz') as model, np.load(base/'model.npz') as ref:
            delta=np.concatenate([(model[f'arr_{i}']-ref[f'arr_{i}']).ravel() for i in range(4)])
        df.loc[(df.seed==seed)&(df.variant==variant),'parameter_l2']=np.linalg.norm(delta)
fields+=['unknown_accepted_benign','benign_alert']
df.to_csv(runs/'audited_metrics.csv',index=False)
lines=[r'\subsection{Isolating the Effect of Client Weighting}',r'Thirty paired development runs used seeds 42--51 and the fixed non-IID class-order scenario on CICIoT2023. Prototype scoring, class-balanced recency sampling, clipping, the training budget and the target calibration rejection rate were matched. The sample-count variant replaces only the aggregation weights. A third variant removes the directional factor from adaptive weighting. The evaluation uses BruteForce and reuses known validation observations for client quality.',r'\begin{table}[htbp]\centering\small',r'\caption{Matched development comparison, mean $\pm$ sample standard deviation over ten seeds. All values are percentages, including AUROC multiplied by 100.}',r'\begin{tabular}{lrrrr}\toprule',r'Rule & Known acc. & Known reject & Unknown recall & AUROC \\',r'\midrule']
for key,label in variants.items():
    part=df[df.variant==key]
    cells=[f'{100*part[k].mean():.2f} $\\pm$ {100*part[k].std():.2f}' for k in fields[:4]]
    lines.append(label+' & '+' & '.join(cells)+r' \\')
lines+=[r'\bottomrule\end{tabular}\end{table}']
full=df[df.variant=='full'].set_index('seed')
base=df[df.variant=='sample-count'].set_index('seed')
direction=df[df.variant=='no-consistency'].set_index('seed')
for part,label in [(full,'Adaptive weighting'),(direction,'Adaptive weighting without direction')]:
    a=100*(part.known_accuracy-base.known_accuracy)
    r=100*(part.unknown_recall-base.unknown_recall)
    lines.append(f'{label} changed known accuracy by {a.mean():+.2f} percentage points on average (range {a.min():+.2f} to {a.max():+.2f}) and unknown recall by {r.mean():+.2f} points (range {r.min():+.2f} to {r.max():+.2f}).')
lines.append(f'The mean total variation distance between adaptive and sample-count weights was {full.weight_tv.mean():.3f}. In the adaptive runs, {100*full.unknown_accepted_benign.mean():.2f} percent of development-unknown observations were accepted as benign, and the benign alert rate averaged {100*full.benign_alert.mean():.2f} percent. These summaries describe seed variation conditional on one split.')
rng=np.random.default_rng(2026)
indices=rng.integers(0,10,size=(20000,10))
for part,label in [(full,'Adaptive'),(direction,'No direction')]:
    a=100*(part.known_accuracy-base.known_accuracy)
    r=100*(part.unknown_recall-base.unknown_recall)
    ac=np.quantile(a.to_numpy()[indices].mean(axis=1),[.025,.975])
    rc=np.quantile(r.to_numpy()[indices].mean(axis=1),[.025,.975])
    lines.append(f'{label} versus sample count: paired 95 percent bootstrap intervals were [{ac[0]:+.2f}, {ac[1]:+.2f}] points for known accuracy and [{rc[0]:+.2f}, {rc[1]:+.2f}] points for unknown recall. The final parameter L2 distance ranged from {part.parameter_l2.min():.4f} to {part.parameter_l2.max():.4f}.')
lines.append(r'\begin{table}[htbp]\centering\small\caption{Paired differences versus sample-count weighting, in percentage points.}\begin{tabular}{lrrrr}\toprule Seed & Adaptive acc. & No-dir. acc. & Adaptive recall & No-dir. recall \\ \midrule')
for seed in sorted(base.index):
    values=[100*(part.loc[seed,metric]-base.loc[seed,metric]) for metric in ['known_accuracy','unknown_recall'] for part in [full,direction]]
    lines.append(str(seed)+' & '+' & '.join(f'{v:+.2f}' for v in values)+r' \\')
lines.append(r'\bottomrule\end{tabular}\end{table}')
(root/'weighting_balanced_sampling.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(df.groupby('variant')[fields+['weight_tv']].mean().to_string())
