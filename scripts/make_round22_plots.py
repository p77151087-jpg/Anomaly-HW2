"""Plot only verified nested-validation results."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
v=json.loads((ROOT/'results/optimization_v22/verification.json').read_text());assert v['passed']
lookup={(r['family'],r['fold_seed']):r for r in v['experiments'] if r['partition_seed']==2120}
names=['AE geometry','Joint ridge','Joint boosting','Inner selected'];seeds=[20261006,20261016]
fig,axes=plt.subplots(1,2,figsize=(7,2.8),sharey=True)
for ax,s in zip(axes,seeds):
    values=[lookup['primary',s]['baseline']['f1']]+[lookup[f,s]['held_out']['f1'] for f in ['linear','boost','primary']]
    ax.barh(range(4),values,color=['#386994','#945f36','#945f36','#945f36'])
    ax.set_yticks(range(4),names,fontsize=9);ax.invert_yaxis();ax.set_xlim(.86,.94);ax.set_xlabel('Pixel F1',fontsize=10);ax.set_title(str(s),fontsize=10)
    for i,x in enumerate(values):ax.text(x+.001,i,f'{x:.5f}',va='center',fontsize=9)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(ROOT/'results/figures/round22_comparison.png',dpi=200);plt.close(fig)
