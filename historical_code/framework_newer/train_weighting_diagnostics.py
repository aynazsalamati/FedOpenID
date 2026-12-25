"""FedOpenID simulator using a precomputed baseline manifest; see README.md."""
import argparse, hashlib, json, sys, time, platform, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score
from prototypes import client_statistics, aggregate_statistics, distance
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fedopenid_baseline_code'))
from train_baseline import FEATURES


def forward(p,x):
    h=np.maximum(0,x@p[0]+p[1]); z=h@p[2]+p[3]; z-=z.max(axis=1,keepdims=True)
    e=np.exp(z); return h,e/e.sum(axis=1,keepdims=True)
def flatten(p): return np.concatenate([v.ravel() for v in p])
def scores(p,x): return 1-forward(p,x)[1].max(axis=1)
def make_prototypes(p, X, y, buffers, classes):
    # Each client encodes only its currently verified local training buffer.
    messages=[]
    for ids in buffers:
        h,_=forward(p,X[ids]); messages.append(client_statistics(h,y[ids],classes))
    return aggregate_statistics(messages)
def unknown_scores(p,x,mode,proto):
    if mode=='softmax': return scores(p,x)
    h,_=forward(p,x); return distance(h,proto[0],proto[1])

def drift(a,b):
    d=a.shape[1]
    return float(np.linalg.norm(a.mean(0)-b.mean(0))/np.sqrt(d)+np.linalg.norm(np.cov(a,rowvar=False)-np.cov(b,rowvar=False))/d)
def fit(p,x,y,age,alarm,steps,learning_rate,rng,class_balance=False):
    model=[v.copy() for v in p]; w=np.exp(-(.01+.03*alarm)*age)
    if class_balance:
        counts=np.bincount(y); w=w/counts[y]
    w/=w.sum()
    for _ in range(steps):
        # Sampling by recency yields an unbiased estimate of weighted empirical loss.
        ix=rng.choice(len(y),size=min(128,len(y)),replace=True,p=w)
        h,prob=forward(model,x[ix]); prob[np.arange(len(ix)),y[ix]]-=1; prob/=len(ix)
        dh=(prob@model[2].T)*(h>0)
        grad=[x[ix].T@dh,dh.sum(0),h.T@prob,prob.sum(0)]
        model=[v-learning_rate*(g+1e-4*v) for v,g in zip(model,grad)]
    return model

def load(root,manifest,development=False):
    m=pd.read_csv(manifest);
    if development: m=m[m['_split'].isin(['train','val','cal','dev_unknown'])].copy()
    required={'_source','_row','_family','_split'}
    if not required.issubset(m): raise ValueError('Manifest is missing required columns')
    if m.duplicated(['_source','_row']).any(): raise ValueError('Duplicate source rows in manifest')
    parts=[]; features=None
    groups=list(m.groupby('_source',sort=True))
    for file_no,(source,group) in enumerate(groups,1):
        print(f'Reading {file_no}/{len(groups)}: {source}', flush=True)
        # Windows paths in an existing manifest also work on non-Windows hosts.
        path=root.joinpath(*source.replace('\\','/').split('/'))
        if not path.is_file(): raise FileNotFoundError(path)
        header=pd.read_csv(path,nrows=0).columns.str.strip().tolist()
        current=[f for f in FEATURES if f in header]
        if features is None: features=current
        if not features or not set(features).issubset(header): raise ValueError(f'Inconsistent features: {source}')
        wanted=group.set_index('_row'); offset=0
        for chunk in pd.read_csv(path,usecols=features,chunksize=100000):
            chunk.columns=chunk.columns.str.strip(); idx=wanted.index[(wanted.index>=offset)&(wanted.index<offset+len(chunk))]
            if len(idx):
                selected=chunk.iloc[idx.to_numpy()-offset].reset_index(drop=True)
                meta=wanted.loc[idx].reset_index(); parts.append(pd.concat([selected,meta],axis=1))
            offset+=len(chunk)
            if offset>int(wanted.index.max()): break
    data=pd.concat(parts,ignore_index=True)
    if len(data)!=len(m): raise ValueError('Some manifest rows do not exist in dataset')
    data[features]=data[features].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    return data,features

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--manifest',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--clients',type=int,default=4); ap.add_argument('--rounds',type=int,default=8); ap.add_argument('--steps',type=int,default=10); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--rho',type=float,default=.05); ap.add_argument('--delay-rounds',type=int,default=0); ap.add_argument('--buffer-size',type=int,default=5000); ap.add_argument('--queue-size',type=int,default=200); ap.add_argument('--omega',type=float,default=.2); ap.add_argument('--scenario',choices=['balanced','noniid_drift'],default='balanced'); ap.add_argument('--prepared-dev',help='Directory of verified development-only cache'); ap.add_argument('--class-balance',action='store_true'); ap.add_argument('--score-mode',choices=['softmax','prototype'],default='softmax'); ap.add_argument('--development',action='store_true',help='Evaluate known validation and development-unknown samples; do not load test rows'); ap.add_argument('--ablation',choices=['full','no-consistency','no-quality','no-shift','fedavg','sample-count'],default='full'); ap.add_argument('--hidden',type=int,default=32); ap.add_argument('--known-only',action='store_true'); ap.add_argument('--reference',choices=['federated','central','local'],default='federated'); ap.add_argument('--xi',type=float,default=.2)
    ap.add_argument('--exponent',type=float,default=1)
    ap.add_argument('--alpha',type=float,default=.5)
    ap.add_argument('--quantity-skew',type=float,default=1)
    ap.add_argument('--noise-clients',type=int,default=0)
    ap.add_argument('--noise-rate',type=float,default=0)
    ap.add_argument('--participation',type=float,default=1)
    ap.add_argument('--update-scale',type=float,default=1)
    a=ap.parse_args()
    if a.reference!='federated' and (not a.known_only or a.score_mode!='softmax'):
        ap.error('Central and local references use known-only evaluation and Softmax')
    if min(a.clients,a.rounds,a.steps,a.buffer_size,a.queue_size)<1 or a.delay_rounds<0 or not 0<a.rho<1 or not 0<=a.omega<=1: ap.error('invalid parameters')
    overall_start=time.perf_counter()
    import importlib.metadata as package_metadata
    def sha256(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    frozen_out=Path(a.out)
    frozen_out.mkdir(parents=True,exist_ok=True)
    frozen={'config':vars(a),'manifest_sha256':sha256(a.manifest),
            'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in (Path(__file__).name,'prototypes.py')},
            'python':platform.python_version(),'platform':platform.platform(),
            'packages':{name:package_metadata.version(name) for name in ('numpy','pandas','scikit-learn')}}
    (frozen_out/'frozen_run.json').write_text(json.dumps(frozen,indent=2),encoding='utf8')
    rng=np.random.default_rng(a.seed)
    if a.prepared_dev:
        if not a.development: ap.error('--prepared-dev requires --development')
        cache=Path(a.prepared_dev); meta=json.loads((cache/'cache_metadata.json').read_text(encoding='utf8'))
        digest=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest(a.manifest)!=meta['manifest_sha256'] or digest(cache/'development.csv.gz')!=meta['cache_sha256']: raise ValueError('Cache or manifest checksum mismatch')
        if str(Path(a.data).resolve())!=meta['data_root']: raise ValueError('Cache was prepared from a different data root')
        data=pd.read_csv(cache/'development.csv.gz',float_precision='round_trip'); features=meta['features']
        if len(data)!=meta['rows'] or not set(data['_split']).issubset({'train','val','cal','dev_unknown'}): raise ValueError('Invalid development cache')
    else:
        data,features=load(Path(a.data),Path(a.manifest),a.development)
    dest=Path(a.out); dest.mkdir(parents=True,exist_ok=True)
    data=data[data['_split'].isin(['train','val','cal','dev_unknown','test'])].copy().reset_index(drop=True)
    train=data['_split'].eq('train'); known=['Benign']+sorted(set(data.loc[train,'_family'])-{'Benign'})
    if len(known)<2 or 'Benign' not in set(data.loc[train,'_family']): raise ValueError('Training must include benign and at least one attack class')
    if a.development and (not data['_split'].eq('dev_unknown').any() or set(data.loc[data['_split'].eq('dev_unknown'),'_family']) & set(known)): raise ValueError('Development unknown families must be present and disjoint from known classes')
    if not set(data.loc[data['_split'].isin(['val','cal']),'_family']).issubset(known): raise ValueError('Unknown family in validation or calibration')
    if data.loc[train,features].isna().all().any(): raise ValueError('Training contains all-missing feature')
    y=data['_family'].map({c:i for i,c in enumerate(known)}).fillna(-1).to_numpy(dtype=int)
    # Assign independently within each family and role, preserving disjoint roles.
    client=np.empty(len(data),dtype=int)
    evaluation_rng=np.random.default_rng(a.seed+1000003)
    for _,g in data[data['_split'].isin(['train','val','cal'])].groupby(['_split','_family']):
        role=g['_split'].iloc[0]
        ids=rng.permutation(g.index.to_numpy())
        if a.scenario=='noniid_drift' and g['_split'].iloc[0]=='train':
            proportions=rng.dirichlet(np.full(a.clients,a.alpha))
            proportions*=np.geomspace(1,a.quantity_skew,a.clients)
            proportions/=proportions.sum()
            if a.clients>4 or a.alpha<.5:
                proportions=.95*proportions+.05/a.clients
            client[ids]=rng.choice(a.clients,size=len(ids),p=proportions)
        else: client[ids]=np.arange(len(ids))%a.clients
    # Evaluation assignment is independent of the ground-truth family.
    for role in ('dev_unknown','test'):
        ids=np.flatnonzero(data['_split'].eq(role).to_numpy())
        if len(ids): client[ids]=evaluation_rng.integers(0,a.clients,size=len(ids))
    data['_client']=client
    C=len(known); H=a.hidden
    scenario_rng=np.random.default_rng(a.seed+27183)
    # Reserve enough verified samples for moment windows in every client.
    train_rows=np.flatnonzero(train.to_numpy())
    for k in range(a.clients):
        while int((client[train_rows]==k).sum())<20:
            donor=np.argmax(np.bincount(client[train_rows],minlength=a.clients))
            move=scenario_rng.choice(train_rows[client[train_rows]==donor])
            client[move]=k
    data['_client']=client
    fitted_y=y.copy()
    noise=np.flatnonzero(train.to_numpy() & (client<a.noise_clients))
    selected=noise[scenario_rng.random(len(noise))<a.noise_rate]
    fitted_y[selected]=(y[selected]+scenario_rng.integers(1,C,size=len(selected)))%C
    clients=[]
    for k in range(a.clients):
        ids=np.flatnonzero(train.to_numpy() & (client==k)); ids=rng.permutation(ids)
        val=np.flatnonzero((data['_split']=='val').to_numpy() & (client==k)); cal=np.flatnonzero((data['_split']=='cal').to_numpy() & (client==k))
        if min(len(ids),len(val),len(cal))<20: raise ValueError(f'Client {k} lacks enough train/validation/calibration samples')
        n=min(50,len(ids)//5)
        if a.scenario=='noniid_drift':
            initial=ids[:4*n]; later=ids[4*n:]; later=later[np.argsort(y[later],kind='stable')]; ids=np.concatenate([initial,later])
        clients.append(dict(ids=ids,val=val,cal=cal,ref=ids[:n],initial=4*n,queue=[],r=1.,n=n))
    # Fit a fixed shared transformation only on the initial simulated development period.
    initial_ids=np.concatenate([c['ids'][:c['initial']] for c in clients])
    initial_manifest=data.iloc[initial_ids][['_source','_row','_family','_split','_client']].copy()
    initial_manifest.to_csv(dest/'preprocessing_initial_rows.csv',index=False)
    if data.iloc[initial_ids][features].isna().all().any(): raise ValueError('All-missing feature in initial development data')
    imp=SimpleImputer(strategy='median'); scaler=StandardScaler()
    scaler.fit(imp.fit_transform(data.iloc[initial_ids][features]))
    X=scaler.transform(imp.transform(data[features])); d=X.shape[1]
    p=[rng.normal(0,.05,(d,H)),np.zeros(H),rng.normal(0,.05,(H,C)),np.zeros(C)]
    reference=np.zeros_like(flatten(p))
    local_models=[[v.copy() for v in p] for _ in clients]
    for c in clients:
        n=c['n']; ids=c['ids']; ref=c['ref']
        base=[drift(X[ref],X[ids[i*n:(i+1)*n]]) for i in range(1,4)]
        c['gamma']=float(np.quantile(base,.95))
    audit=[]
    for k,c in enumerate(clients):
        later=c['ids'][c['initial']:]; mid=len(later)//2
        for phase,idx in [('initial',c['ids'][:c['initial']]),('early',later[:mid]),('late',later[mid:])]:
            for cl,name in enumerate(known): audit.append({'client':k,'phase':phase,'class':name,'count':int((y[idx]==cl).sum())})
    pd.DataFrame(audit).to_csv(dest/'scenario_counts.csv',index=False)
    logs=[]; thresholds=[]; round_times=[]; fit_times=[]
    train_start=time.perf_counter()
    for t in range(a.rounds):
        round_start=time.perf_counter()
        print(f'Round {t+1}/{a.rounds}', flush=True)
        updates=[]; meta=[]; raw_updates=[]
        buffers=[]; current_windows=[]; ages_per_client=[]
        for c in clients:
            remaining=len(c['ids'])-c['initial']
            observed=c['initial']+int(remaining*(t+1)/a.rounds)
            verified=c['initial']+int(remaining*max(0,t+1-a.delay_rounds)/a.rounds)
            start=max(0,verified-a.buffer_size)
            buffers.append(c['ids'][start:verified]); current_windows.append(c['ids'][max(0,observed-50):observed])
            ages_per_client.append((observed-1-np.arange(start,verified))*a.rounds/max(1,len(c['ids'])))
        proto=make_prototypes(p,X,fitted_y,buffers,C) if a.score_mode=='prototype' else None
        for k,c in enumerate(clients):
            buf=buffers[k]; n=len(buf); cur=current_windows[k]
            ds=drift(X[c['ref']],X[cur]); alarm=int(ds>c['gamma'])
            cal_scores=np.sort(unknown_scores(p,X[c['cal']],a.score_mode,proto)); current_tau=cal_scores[int(np.ceil((1-a.rho)*len(cal_scores)))-1]
            flags=unknown_scores(p,X[cur],a.score_mode,proto)>current_tau; rejection=float(flags.mean())
            c['queue']=list(dict.fromkeys(c['queue']+cur[flags].tolist()))[-a.queue_size:]
            ages=ages_per_client[k]
            fit_start=time.perf_counter()
            start_model=local_models[k] if a.reference=='local' else p
            local=p if a.reference=='central' else fit(start_model,X[buf],fitted_y[buf],np.zeros_like(ages) if a.ablation=='fedavg' else ages,0 if a.ablation in ('no-shift','fedavg') else alarm,a.steps,.03,rng,a.class_balance); fit_times.append(time.perf_counter()-fit_start)
            if a.reference=='local': local_models[k]=local
            pred=forward(local,X[c['val']])[1].argmax(1); supported=[i for i in range(C) if (y[c['val']]==i).sum()>=2]
            if supported: c['r']=.8*c['r']+.2*f1_score(y[c['val']],pred,labels=supported,average='macro',zero_division=0)
            # The sign reversal changes only the transmitted update, after clean validation.
            # Label noise instead changes local training labels before clean validation.
            delta=[(u-v)*(a.update_scale if k==0 else 1) for u,v in zip(local,p)]
            dv=flatten(delta)
            raw_updates.append(dv)
            norm=np.linalg.norm(dv); rn=np.linalg.norm(reference); q=1. if min(norm,rn)<1e-12 else .1+.9*(1+np.clip(dv@reference/(norm*rn),-1,1))/2
            updates.append([v*(1 if a.ablation=='fedavg' else min(1,1/(norm+1e-12))) for v in delta]); meta.append((n,c['r'],q,ds,alarm,norm,rejection,int(rejection>a.omega),len(c['queue'])))
        active=scenario_rng.choice(a.clients,size=max(1,round(a.clients*a.participation)),replace=False)
        pi=np.zeros(a.clients)
        pi[active]=[meta[k][0] for k in active]
        pi/=pi.sum()
        quality=np.array([1 if a.ablation=='no-quality' else 1e-6+m[1] for m in meta])
        consistency=np.array([1 if a.ablation=='no-consistency' else m[2] for m in meta])
        raw=pi*(quality*consistency)**a.exponent
        w=pi if a.ablation in ('fedavg','sample-count') else (1-a.xi)*raw/raw.sum()+a.xi*pi
        if a.reference=='central':
            pooled=np.concatenate(buffers)
            p=fit(p,X[pooled],y[pooled],np.concatenate(ages_per_client),0,
                  a.clients*a.steps,.03,rng,a.class_balance)
        g=[sum(w[k]*updates[k][j] for k in range(a.clients)) for j in range(4)]
        if a.reference=='federated': p=[v+u for v,u in zip(p,g)]
        affected=np.arange(a.clients)<max(a.noise_clients,int(a.update_scale!=1))
        clean=[flatten(updates[k]) for k in active if not affected[k]]
        def cosine(u,v):
            nu,nv=np.linalg.norm(u),np.linalg.norm(v)
            return float(np.clip(np.dot(u,v)/(nu*nv),-1,1)) if min(nu,nv)>=1e-12 else None
        clean_reference_cosine=cosine(np.mean(clean,axis=0),reference) if clean else None
        update_cosines=[cosine(v,reference) for v in raw_updates]
        reference=.9*reference+.1*flatten(g)
        proto=make_prototypes(p,X,fitted_y,buffers,C) if a.score_mode=='prototype' else None
        thresholds=[]
        for k,c in enumerate(clients):
            s=np.sort(unknown_scores(p,X[c['cal']],a.score_mode,proto)); tau=float(s[int(np.ceil((1-a.rho)*len(s)))-1]); thresholds.append(tau)
            logs.append(dict(round=t,client=k,n=meta[k][0],quality=meta[k][1],consistency=meta[k][2],drift_score=meta[k][3],alarm=meta[k][4],update_norm=meta[k][5],rejection_rate=meta[k][6],rejection_alarm=meta[k][7],queue_size=meta[k][8],weight=w[k],sample_weight=pi[k],threshold=tau,affected=bool(affected[k]),update_reference_cosine=update_cosines[k],clean_reference_cosine=clean_reference_cosine))
        round_times.append(time.perf_counter()-round_start)
    train_seconds=time.perf_counter()-train_start
    test=np.flatnonzero(data['_split'].isin(['val','dev_unknown'] if a.development else ['test']).to_numpy()); infer_start=time.perf_counter(); prob=forward(p,X[test])[1]; s=unknown_scores(p,X[test],a.score_mode,proto); inference_seconds=time.perf_counter()-infer_start; reject=s>np.array(thresholds)[client[test]]; unknown=y[test]<0
    if a.reference=='local':
        for k,model in enumerate(local_models):
            mask=client[test]==k
            if mask.any():
                prob[mask]=forward(model,X[test[mask]])[1]
                s[mask]=1-prob[mask].max(axis=1)
    if a.known_only: reject=np.zeros(len(test),dtype=bool)
    if (not unknown.any() and not a.known_only) or unknown.all(): raise ValueError('Test must contain known and held-out unknown samples')
    pred=prob.argmax(1); metrics={'known_accuracy':float((pred[~unknown]==y[test][~unknown]).mean()),'known_rejection_rate':float(reject[~unknown].mean()),'unknown_recall':float(reject[unknown].mean()) if unknown.any() else None,'unknown_auroc':float(roc_auc_score(unknown,s)) if unknown.any() else None, 'score_mode':a.score_mode,'evaluation':'development (known validation reused for client quality)' if a.development else 'test', 'known_classes':known,'features':features,'warning':'Pilot simulation; random row or file partition is not necessarily chronological or session-independent.'}
    per_client=[]
    for k in range(a.clients):
        mask=client[test]==k; known_mask=mask & ~unknown; unknown_mask=mask & unknown
        per_client.append({'client':k,'known_count':int(known_mask.sum()),'unknown_count':int(unknown_mask.sum()),'known_accuracy':float((pred[known_mask]==y[test][known_mask]).mean()) if known_mask.any() else None,'known_rejection_rate':float(reject[known_mask].mean()) if known_mask.any() else None,'unknown_recall':float(reject[unknown_mask].mean()) if unknown_mask.any() else None})
    pd.DataFrame(per_client).to_csv(dest/'per_client_metrics.csv',index=False)
    families=data.iloc[test]['_family'].to_numpy(); per_family=[]
    for family in sorted(set(families)):
        mask=families==family; known_mask=mask & ~unknown
        per_family.append({'family':family,'count':int(mask.sum()),'known':bool(known_mask.any()),'rejection_rate':float(reject[mask].mean()),'known_accuracy_before_rejection':float((pred[known_mask]==y[test][known_mask]).mean()) if known_mask.any() else None,'correct_and_accepted_rate':float(((pred[known_mask]==y[test][known_mask]) & ~reject[known_mask]).mean()) if known_mask.any() else None})
    pd.DataFrame(per_family).to_csv(dest/'per_family_metrics.csv',index=False)
    metrics['known_macro_f1_before_rejection']=float(f1_score(y[test][~unknown],pred[~unknown],labels=np.arange(C),average='macro',zero_division=0))
    if a.known_only:
        matrix=pd.crosstab(pd.Categorical(families,categories=known),pd.Categorical([known[i] for i in pred],categories=known),dropna=False)
        matrix.to_csv(dest/'known_confusion.csv')
    benign=(families=='Benign')
    metrics['benign_alert_rate']=float(((pred[benign]!=0)|reject[benign]).mean()) if benign.any() else None
    pd.DataFrame(logs).to_csv(dest/'rounds.csv',index=False)
    result=data.iloc[test][[c for c in ('_source','_row','_fine','_family','_client') if c in data.columns]].copy(); result['score']=s; result['rejected']=reject; result['predicted_known']=[known[i] for i in pred]; result.to_csv(dest/'predictions.csv',index=False)
    if not a.known_only:
        calibration=[]
        for k,c in enumerate(clients):
            idx=c['cal']
            frame=data.iloc[idx][[col for col in ('_source','_row','_fine','_family','_client') if col in data.columns]].copy()
            frame['score']=unknown_scores(p,X[idx],a.score_mode,proto)
            frame['predicted_known']=[known[i] for i in forward(p,X[idx])[1].argmax(1)]
            calibration.append(frame)
        pd.concat(calibration).to_csv(dest/'calibration_scores.csv',index=False)
    # Logical payload accounting: no network or serialization is performed.
    model_bytes=sum(v.nbytes for v in p); hidden=H; stats_per_client=C*(8+2*hidden*8); proto_broadcast=C*hidden*8+hidden*8+C*8
    payload={'model_parameter_count':sum(v.size for v in p),'parameter_dtype':str(p[0].dtype),'model_bytes_per_transfer':model_bytes,'model_upload_bytes_per_round':a.clients*model_bytes,'initial_model_broadcast_bytes_per_round':a.clients*model_bytes,'post_round_model_broadcast_bytes_per_round':a.clients*model_bytes,'prototype_stat_upload_bytes_per_round':2*a.clients*stats_per_client if a.score_mode=='prototype' else 0,'prototype_broadcast_bytes_per_round':2*a.clients*proto_broadcast if a.score_mode=='prototype' else 0,'assumption':'Logical unicast payloads only: two prototype-statistic exchanges and broadcasts per round; count uint64, values float64; excludes quality metadata, headers, retries, security, and transfer reuse; no actual network traffic.'}
    timing={'training_rounds_wall_seconds':train_seconds,'round_wall_seconds':round_times,'local_fit_seconds':fit_times,'mean_local_fit_seconds':float(np.mean(fit_times)),'test_batch_inference_seconds':inference_seconds,'test_samples':int(len(test)),'test_batch_us_per_sample':float(1e6*inference_seconds/len(test)),'inference_scope':'Two model forward passes plus prototype scoring when enabled; preprocessed batch, excludes preprocessing, calibration and network; not single-sample latency.','total_wall_seconds_before_output':time.perf_counter()-overall_start,'platform':platform.platform(),'processor':platform.processor(),'python':platform.python_version(),'numpy':np.__version__,'memory':'Not measured; simulator process memory is not an edge-device measurement.'}
    (dest/'resource_measurements.json').write_text(json.dumps({'timing':timing,'payload_estimates':payload},indent=2),encoding='utf8')
    (dest/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8'); (dest/'config.json').write_text(json.dumps(vars(a),indent=2),encoding='utf8')
    np.savez(dest/'model.npz',*p,imputer=imp.statistics_,mean=scaler.mean_,scale=scaler.scale_,thresholds=thresholds, **({'prototypes':proto[0],'prototype_variance':proto[1],'prototype_counts':proto[2]} if proto is not None else {}))
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()

