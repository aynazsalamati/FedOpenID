from pathlib import Path
import math
import csv
root=Path(__file__).resolve().parent
with (root/'development_results_v3/weighting_balanced_sampling/audited_metrics.csv').open(newline='') as stream:
    runs={(int(r['seed']),r['variant']):r for r in csv.DictReader(stream)}
lines=[r'\begin{figure}[htbp]\centering',r'\begin{tikzpicture}[x=0.82cm,y=0.75cm,font=\small]']
for panel,(field,title) in enumerate([('known_accuracy','Known accuracy'),('unknown_recall','Unknown recall')]):
    marks=[]
    for seed in range(42,52):
        base=float(runs[seed,'sample-count'][field])
        for method,color,offset in [('full','blue',-.12),('no-consistency','red',.12)]:
            marks.append((seed-41+offset,100*(float(runs[seed,method][field])-base),color))
    scale=max(0.1,max(abs(y) for _,y,_ in marks))
    upper=math.ceil(scale*10)/10
    lines.append(r'\begin{scope}[yshift='+str(-5.3*panel)+'cm]')
    lines.extend([r'\draw[gray] (0.5,-1.7) rectangle (10.5,1.7);',r'\draw[dashed,gray] (0.5,0)--(10.5,0);'])
    for fraction in [-1,0,1]:
        lines.append(fr'\node[anchor=east] at (0.5,{1.5*fraction}) {{{upper*fraction:+.1f}}};')
    for seed in range(42,52):
        lines.append(fr'\node[below] at ({seed-41},-1.7) {{{seed}}};')
    for x,y,color in marks:
        lines.append(fr'\fill[{color}] ({x:.2f},{1.5*y/upper:.4f}) circle (2pt);')
    lines.append(fr'\node at (5.5,2.1) {{{title} (percentage points)}};')
    lines.append(r'\end{scope}')
lines.extend([r'\node at (5.5,-8.4) {Seed\quad \textcolor{blue}{Adaptive}\quad \textcolor{red}{Adaptive without direction}};',r'\end{tikzpicture}',r'\caption{Paired differences versus sample-count weighting with class-balanced local sampling. Each point represents a simulation seed on the same development partition. The two panels have separate vertical scales.}',r'\label{fig:paired-weighting}',r'\end{figure}'])
(root/'paired_weighting_figure.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
