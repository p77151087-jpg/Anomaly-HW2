"""Render verified experimental data with fonts sized for the Word report."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
v=json.loads((ROOT/'results/optimization_v15/verification.json').read_text(encoding='utf-8'))
assert v['passed']
variants=['ae_geometry','old_unet','recalibrated_full','matched_tiles','full_precision_s42']
labels=['AE\ngeom.','Old\nU-Net','New\nthr.','256\ntiles','Full\ns42']
if v['robustness_seed123_performed']:
    variants.append('full_precision_s123');labels.append('Full\ns123')
fig,axes=plt.subplots(1,2,figsize=(9,3.25),sharey=True)
for ax,seed in zip(axes,[20261006,20261016]):
    rows=[next(r for r in v['experiments'] if r['variant']==name and r['fold_seed']==seed) for name in variants]
    x=np.arange(len(rows))
    ax.bar(x-.18,[r['pooled_fitting']['f1'] for r in rows],.36,label='Fitting',color='#AAB7C4')
    ax.bar(x+.18,[r['held_out']['f1'] for r in rows],.36,label='Held-out',color='#356B92')
    ax.set_xticks(x,labels,fontsize=13);ax.tick_params(axis='y',labelsize=12)
    ax.set_title(f'Fold seed {seed}',fontsize=14);ax.set_ylim(0,1)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axes[0].set_ylabel('Pixel F1',fontsize=14)
axes[1].legend(loc='lower left',fontsize=12)
fig.tight_layout(pad=.7)
fig.savefig(ROOT/'results/figures/round15_unet_report.png',dpi=220)
plt.close(fig)
print('Report plot rendered from verified counts')
