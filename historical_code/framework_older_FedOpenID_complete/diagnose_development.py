"""Summarize an existing development run, without selecting parameters."""
import argparse,json
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();d=Path(a.run)
    metrics=json.loads((d/'metrics.json').read_text(encoding='utf8'))
    if not metrics.get('evaluation','').startswith('development'): raise ValueError('Only development runs can be diagnosed with this tool')
    x=pd.read_csv(d/'predictions.csv'); rows=[]
    for fam,g in x.groupby('_family'):
        rows.append({'family':fam,'n':len(g),'median_score':g.score.median(),'score_p95':g.score.quantile(.95),'rejection_rate':g.rejected.mean(),'most_common_prediction':g.predicted_known.value_counts().index[0]})
    out=pd.DataFrame(rows);out.to_csv(d/'development_diagnostics.csv',index=False);print(out.to_string(index=False))
if __name__=='__main__': main()
