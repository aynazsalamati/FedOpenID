"""Audit existing predictions by fine label without rerunning or selecting a model."""
import argparse
from pathlib import Path
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--manifest',required=True);a=p.parse_args();run=Path(a.run)
 pred=pd.read_csv(run/'predictions.csv'); manifest=pd.read_csv(a.manifest)
 x=pred.merge(manifest[['_source','_row','_fine','_split']],on=['_source','_row'],how='left',validate='one_to_one')
 if x._fine.isna().any() or not x._split.eq('test').all(): raise ValueError('Missing or non-test manifest rows')
 rows=[]
 for fine,g in x.groupby('_fine'):
  rows.append({'attack_type':fine,'family':g._family.iloc[0],'n':len(g),'rejection_rate':g.rejected.mean(),'accepted_as_benign':int(((g.predicted_known=='Benign') & ~g.rejected).sum()),'most_common_known_prediction':g.predicted_known.value_counts().index[0]})
 out=pd.DataFrame(rows).sort_values(['family','attack_type']);out.to_csv(run/'per_attack_type.csv',index=False);print(out.to_string(index=False))
if __name__=='__main__': main()
