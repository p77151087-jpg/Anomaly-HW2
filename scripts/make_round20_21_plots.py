"""Plot independently verified held F1 only, without fresh model evaluation."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
v=json.loads((ROOT/'results/optimization_v20/verification.json').read_text())
w=json.loads((ROOT/'results/optimization_v21/verification.json').read_text());assert v['passed'] and w['passed']
lookup={(r['arm'],r['fold_seed']):r for r in v['experiments'] if r['training_seed']==42}
width={r['fold_seed']:r for r in w['experiments'] if r['partition_seed']==2120}
names=['AE\ngeometry','DTD\nresize','DTD\nnative','Class8\nresize','Class8\nnative','Width\nprofile'];fig,axes=plt.subplots(1,2,figsize=(7,3.2),sharey=True)
for j,seed in enumerate((20261006,20261016)):
    values=[lookup['inner_selected',seed]['baseline_f1'],*[lookup[arm,seed]['held_out']['f1'] for arm in ['resize_dtd','patch_dtd','resize_class8','patch_class8']],width[seed]['held_out']['f1']]
    ax=axes[j];ax.barh(np.arange(6),values,height=.6,color=['#416783','#A36D3A'][j])
    for y,value in enumerate(values):ax.text(value+.018,y,f'{value:.3f}',ha='left',va='center',fontsize=11)
    ax.set_title(str(seed),fontsize=11);ax.set_xlim(0,1.16);ax.set_xlabel('Held pixel F1',fontsize=10)
    ax.spines[['top','right']].set_visible(False);ax.xaxis.grid(True,alpha=.2);ax.set_axisbelow(True)
axes[0].set_yticks(np.arange(6),names,fontsize=10);axes[0].invert_yaxis();fig.tight_layout(w_pad=1.5)
fig.savefig(ROOT/'results/figures/round20_21_comparison.png',dpi=170);plt.close(fig)
