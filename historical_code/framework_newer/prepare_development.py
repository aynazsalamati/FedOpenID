"""Prepare a reusable development-only local cache; never includes test rows."""
import argparse, hashlib, json
from pathlib import Path
from train_federated import load

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    data,features=load(Path(a.data),Path(a.manifest),True)
    if not set(data['_split']).issubset({'train','val','cal','dev_unknown'}): raise ValueError('Unexpected split')
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    cache=dest/'development.csv.gz';data.to_csv(cache,index=False,compression='gzip',float_format='%.17g')
    meta={'manifest_sha256':digest(a.manifest),'cache_sha256':digest(cache),'features':features,'rows':len(data),'data_root':str(Path(a.data).resolve()),'warning':'Derived local data; protect as sensitive. Does not verify later source-file changes.'}
    (dest/'cache_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('Prepared',len(data),'development rows; no test rows')
if __name__=='__main__': main()
