import argparse, copy, hashlib, json, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, classification_report, confusion_matrix

FEATURES = ['flow_duration','Header_Length','Protocol Type','Duration','Rate','Srate','Drate',
'fin_flag_number','syn_flag_number','rst_flag_number','psh_flag_number','ack_flag_number',
'ece_flag_number','cwr_flag_number','ack_count','syn_count','fin_count','urg_count','rst_count',
'HTTP','HTTPS','DNS','Telnet','SMTP','SSH','IRC','TCP','UDP','DHCP','ARP','ICMP','IPv','LLC',
'Tot sum','Min','Max','AVG','Std','Tot size','IAT','Number','Magnitue','Radius','Covariance','Variance','Weight']

def family(label):
    s=str(label).strip().lower().replace('_','').replace('-','').replace(' ','')
    if s in ('benign','benigntraffic','benignfinal'): return 'Benign'
    if s.startswith('ddos'): return 'DDoS'
    if s.startswith('dos'): return 'DoS'
    if s.startswith('mirai'): return 'Mirai'
    if s.startswith('recon') or s=='vulnerabilityscan': return 'Recon'
    if s in ('dictionarybruteforce','bruteforce'): return 'BruteForce'
    if s in ('dnsspoofing','mitmarpspoofing','spoofing'): return 'Spoofing'
    if s in ('backdoormalware','browserhijacking','commandinjection','sqlinjection','uploadingattack','xss','web','webbased'): return 'Web'
    raise ValueError(f'Unmapped label {label!r}. Supply original named attack labels, not binary labels; review family().')

def clean_columns(frame):
    frame.columns=frame.columns.astype(str).str.strip()
    if frame.columns.duplicated().any(): raise ValueError('Duplicate column names after trimming.')
    return frame

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,help='Directory containing CSV files recursively')
    p.add_argument('--out',default='runs/baseline')
    p.add_argument('--label-column',default='label')
    p.add_argument('--features-file',help='JSON list of numeric traffic features; never include label/ID metadata')
    p.add_argument('--unknown',nargs='+',default=['Web','BruteForce','Spoofing'])
    p.add_argument('--split',choices=['file','row'],default='file')
    p.add_argument('--max-per-label',type=int,default=5000,help='Global random-priority cap per original fine label')
    p.add_argument('--chunksize',type=int,default=100000)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--rho',type=float,default=.05)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if not 0<a.rho<1 or min(a.max_per_label,a.epochs,a.batch_size)<1: p.error('Invalid positive parameters or rho.')
    root=Path(a.data); dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    files=sorted(root.rglob('*.csv'))
    if not files: raise ValueError('No CSV files found.')
    rng=np.random.default_rng(a.seed)
    first=clean_columns(pd.read_csv(files[0],nrows=0))
    # FOLDER_LABEL_SUPPORT_V1
    if a.label_column not in first:
        for source_path in files:
            family(source_path.parent.name)
        print('No label column in first CSV. Using recognized parent-folder labels when missing.', flush=True)
    features=json.loads(Path(a.features_file).read_text()) if a.features_file else [c for c in FEATURES if c in first]
    forbidden={'label','attack_class','category','binary_label','source','source_file','split','timestamp','ts','id'}
    if not features or len(set(features))!=len(features): raise ValueError('Empty or duplicate feature list.')
    if any(f==a.label_column or f.lower() in forbidden for f in features): raise ValueError('Label/metadata cannot be a feature.')
    pools={}; scanned=0
    for file_number, path in enumerate(files, 1):
        print(f'[{file_number}/{len(files)}] Reading {path.parent.name}/{path.name}', flush=True)
        offset=0
        for block in pd.read_csv(path,chunksize=a.chunksize):
            block=clean_columns(block)
            if a.label_column not in block.columns:
                folder_label = path.parent.name
                family(folder_label)
                block[a.label_column] = folder_label
            missing=set(features+[a.label_column])-set(block.columns)
            if missing: raise ValueError(f'{path}: missing columns {missing}')
            x=block[features].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
            labels=block[a.label_column].astype(str).str.strip()
            x['_fine']=labels
            x['_family']=labels.map(family)
            # Duplicate rows (including fine label) receive the same deterministic priority.
            hashes=pd.util.hash_pandas_object(x,index=False).astype('uint64')
            x['_hash']=hashes
            x['_priority']=[int.from_bytes(hashlib.blake2b(f'{a.seed}:{h}'.encode(),digest_size=8).digest(),'little') for h in hashes]
            x['_source']=str(path.relative_to(root))
            x['_row']=np.arange(offset,offset+len(block))
            offset+=len(block);scanned+=len(block)
            for lab,g in x.groupby('_fine',sort=False):
                merged=pd.concat([pools[lab],g],ignore_index=True) if lab in pools else g
                pools[lab]=merged.drop_duplicates('_hash').nsmallest(a.max_per_label,'_priority').copy()
    data=pd.concat(pools.values(),ignore_index=True).reset_index(drop=True)
    unknown=set(a.unknown)
    allowed={'Web','BruteForce','Spoofing','DDoS','DoS','Recon','Mirai'}
    if not unknown<=allowed: raise ValueError(f'Unknown families must be among {allowed}; Benign must remain known.')
    if not unknown<=set(data['_family']): raise ValueError('Some requested unknown families are absent.')
    is_u=data['_family'].isin(unknown)
    data['_split']='unused_unknown'
    if a.split=='file':
        if len(files)<8: raise ValueError('File split requires at least 8 files. Row split is a weaker smoke-test alternative.')
        names=np.array([str(f.relative_to(root)) for f in files]);rng.shuffle(names)
        n=len(names);b1=int(.60*n);b2=int(.75*n);b3=int(.85*n)
        groups={'train':names[:b1],'val':names[b1:b2],'cal':names[b2:b3],'test':names[b3:]}
        for split,names_ in groups.items(): data.loc[data['_source'].isin(names_),'_split']=split
        data.loc[is_u & (data['_split']!='test'),'_split']='unused_unknown'
    else:
        warnings.warn('ROW SPLIT: correlated flows/sessions may cross subsets. Not a final publication protocol.')
        for lab,g in data[~is_u].groupby('_fine'):
            ids=rng.permutation(g.index);n=len(ids)
            if n<20: raise ValueError(f'{lab}: fewer than 20 sampled rows; increase cap/data.')
            for split,part in zip(['train','val','cal','test'],np.split(ids,[int(.60*n),int(.75*n),int(.85*n)])):
                data.loc[part,'_split']=split
        data.loc[is_u,'_split']='test'
    parts={s:data[data['_split']==s] for s in ['train','val','cal','test']}
    if any(len(v)==0 for v in parts.values()): raise ValueError('Empty subset. Change data/split seed; never tune against test scores.')
    known=set(data.loc[~is_u,'_family'])
    for s in ['train','val','cal']:
        if set(parts[s]['_family'])!=known: raise ValueError(f'{s} lacks known-class coverage. Use more files, a prespecified split, or row smoke test.')
    if not unknown<=set(parts['test']['_family']): raise ValueError('Test lacks held-out families. Redesign file grouping before training.')
    if not known<=set(parts['test']['_family']): raise ValueError('Test lacks known-class coverage.')
    # Preserve audit manifests before model fitting; include unused unknowns explicitly.
    data[['_source','_row','_hash','_fine','_family','_split']].to_csv(dest/'manifest.csv',index=False)
    counts=data.groupby(['_split','_family']).size().rename('n').reset_index()
    counts.to_csv(dest/'class_counts.csv',index=False)
    imputer=SimpleImputer(strategy='median')
    all_missing=parts['train'][features].isna().all()
    if all_missing.any(): raise ValueError(f'All-missing train features: {list(all_missing[all_missing].index)}')
    scaler=StandardScaler()
    xt=scaler.fit_transform(imputer.fit_transform(parts['train'][features])).astype('float32')
    xs={s:scaler.transform(imputer.transform(parts[s][features])).astype('float32') for s in ['val','cal','test']}
    enc=LabelEncoder().fit(sorted(known));yt=enc.transform(parts['train']['_family']);yv=enc.transform(parts['val']['_family'])
    if len(enc.classes_)<2: raise ValueError('At least two known classes required.')
    model=MLPClassifier(hidden_layer_sizes=(64,32),batch_size=min(a.batch_size,len(yt)),random_state=a.seed,learning_rate_init=.001,shuffle=True)
    best=None;best_f1=-1;history=[]
    for epoch in range(1,a.epochs+1):
        model.partial_fit(xt,yt,classes=np.arange(len(enc.classes_)))
        pred=model.predict(xs['val']);score=f1_score(yv,pred,average='macro',zero_division=0)
        history.append({'epoch':epoch,'train_loss':model.loss_,'val_macro_f1':score})
        if score>best_f1: best_f1=score;best=copy.deepcopy(model)
    model=best
    pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
    cal_score=1-model.predict_proba(xs['cal']).max(axis=1)
    j=int(np.ceil((1-a.rho)*len(cal_score)));threshold=float(np.sort(cal_score)[j-1])
    probs=model.predict_proba(xs['test']);score=1-probs.max(axis=1)
    pred=enc.inverse_transform(probs.argmax(axis=1));reject=score>threshold
    true=parts['test']['_family'].to_numpy();u=np.isin(true,list(unknown));k=~u
    final=pred.copy().astype(object);final[reject]='Unknown'
    target=true.astype(object).copy();target[u]='Unknown'
    metrics={'seed':a.seed,'split_protocol':a.split,'best_val_macro_f1':float(best_f1),
      'threshold':threshold,'calibration_known_rejection':float((cal_score>threshold).mean()),
      'known_accuracy_before_rejection':float(accuracy_score(true[k],pred[k])),
      'known_macro_f1_before_rejection':float(f1_score(true[k],pred[k],labels=enc.classes_,average='macro',zero_division=0)),
      'known_correct_and_accepted_rate':float(((pred[k]==true[k]) & ~reject[k]).mean()),
      'known_rejection_rate':float(reject[k].mean()),'unknown_recall':float(reject[u].mean()),
      'unknown_auroc':float(roc_auc_score(u,score)),
      'rows_scanned':scanned,'rows_sampled':len(data),'features':features,'known_classes':list(enc.classes_),
      'unknown_families':sorted(unknown),'training_epochs_selected':history[int(np.argmax([h['val_macro_f1'] for h in history]))]['epoch']}
    benign=true=='Benign'
    metrics['benign_alert_rate']=float(((final[benign]!='Benign')).mean()) if benign.any() else None
    (dest/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    report=classification_report(target,final,output_dict=True,zero_division=0)
    pd.DataFrame(report).transpose().to_csv(dest/'classification_report.csv')
    labels=list(enc.classes_)+['Unknown']
    pd.DataFrame(confusion_matrix(target,final,labels=labels),index=labels,columns=labels).to_csv(dest/'confusion_matrix.csv')
    predictions=parts['test'][['_source','_row','_fine','_family']].copy()
    predictions['unknown_score']=score;predictions['predicted_known']=pred;predictions['rejected']=reject;predictions['final_prediction']=final
    predictions.to_csv(dest/'test_predictions.csv',index=False)
    joblib.dump({'model':model,'imputer':imputer,'scaler':scaler,'encoder':enc,'features':features,'threshold':threshold},dest/'baseline.joblib')
    (dest/'config.json').write_text(json.dumps(vars(a),indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
