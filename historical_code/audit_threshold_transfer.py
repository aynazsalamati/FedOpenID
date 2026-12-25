from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_curve
root=Path(__file__).resolve().parent
runs={'Softmax':'real_results_softmax','Prototype':'real_results'}
groups=['Benign','DDoS','DoS','Mirai','Recon','Web','Spoofing']
rates={}; operating={}
for method,directory in runs.items():
    p=pd.read_csv(root/directory/'predictions.csv')
    unknown=p._family.isin(['Web','Spoofing'])
    fpr,tpr,_=roc_curve(unknown,p.score,drop_intermediate=False)
    valid=fpr<=.05
    i=valid.nonzero()[0][-1]
    operating[method]=(100*fpr[i],100*tpr[i])
    rates[method]=p.groupby('_family').rejected.agg(['size','mean'])
m=pd.read_csv(root/'fedopenid/fedopenid_framework/splits/file_pilot/manifest.csv')
recon=m[m._family.eq('Recon')]
roles={k:', '.join(sorted(g._fine.unique())).replace('_',r'\_') for k,g in recon.groupby('_split')}
assert recon.groupby('_fine')._split.nunique().max()==1
lines=[r'\subsection{Threshold Transfer and Subtype Coverage}',r'The Softmax AUROC of 0.159 on this test indicates predominantly reversed rankings: held-out samples tend to receive lower unknownness scores than known samples. Its higher development AUROC on BruteForce concerns a different family and training setup. Prototype AUROC on the exploratory test was 0.546, close to the chance reference of 0.5. We retain the original score direction.',r'The nominal calibration target was 5 percent. Known rejection on the test was 0.69 percent for Softmax and 3.61 percent for Prototype. DDoS accounts for 50.1 percent of calibration and 39.2 percent of known test observations. Composition and within-class shifts are plausible contributors. Table~\ref{tab:rejection-by-family} gives family-specific rates. The fixed-FPR diagnostic pools scores across clients and selects the highest empirical TPR at FPR at most 5 percent. It uses test labels to trace the ROC and does not define a deployed threshold.']
for method,(fpr,tpr) in operating.items():
    lines.append(fr'{method} achieved {tpr:.2f}\% unknown TPR at an empirical known FPR of {fpr:.2f}\%.')
lines.extend([r'\begin{table}[htbp]\centering\small\caption{Rejection rates at the deployed client thresholds by test family.}\label{tab:rejection-by-family}',r'\begin{tabular}{lrrr}\toprule Family & Count & Softmax (\%) & Prototype (\%) \\ \midrule'])
for family in groups:
    n=int(rates['Softmax'].loc[family,'size'])
    assert n==rates['Prototype'].loc[family,'size']
    lines.append(f"{family} & {n} & {100*rates['Softmax'].loc[family,'mean']:.2f} & {100*rates['Prototype'].loc[family,'mean']:.2f}"+r' \\')
lines.append(r'\bottomrule\end{tabular}\end{table}')
lines.append(f"The manifest assigns each Recon subtype to a single role: training ({roles['train']}), validation ({roles['val']}), calibration ({roles['cal']}) and test ({roles['test']}). Thus the Recon test measures transfer to a held-out subtype within a known family. Calibration and test also have different Recon subtype coverage. Only 258 benign samples enter training and 118 enter test. These supports constrain interpretation of the benign alert rate.")
(root/'threshold_transfer.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(operating,roles)
