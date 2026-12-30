"""Plot verified CW-SSIM validation results with fixed arm labels."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
v=json.loads((ROOT/'results/optimization_v23/verification.json').read_text(encoding='utf-8'));assert v['passed']
lookup={(r['arm'],r['fold_seed']):r for r in v['experiments'] if r['inner_seed']==2320}
labels=['AE baseline','CW 10%','CW 25%','CW 50%','CW 100%','Inner selected']
arms=['0','1','2','3','4','primary']
fig,axes=plt.subplots(1,2,figsize=(8,3.0),sharex=True)
for ax,seed in zip(axes,[20261006,20261016]):
    values=[lookup[a,seed]['held_out']['f1'] for a in arms]
    ax.barh(range(6),values,color=['#787878']+['#7797b5']*4+['#285c87'])
    ax.set_yticks(range(6),labels,fontsize=8);ax.invert_yaxis();ax.set_xlim(0,1.05)
    for i,f in enumerate(values):ax.text(min(f+.015,.96),i,f'{f:.4f}',va='center',fontsize=8)
    ax.set_title(f'Partition {seed}',fontsize=9);ax.set_xlabel('Held-out pixel F1',fontsize=9)
fig.tight_layout();target=ROOT/'results/figures/round23_comparison.png';fig.savefig(target,dpi=180);plt.close(fig)
print(target)
