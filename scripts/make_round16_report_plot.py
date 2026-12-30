"""Readable Word display of verified results; no inference or metric selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'results/optimization_v16/verification.json').read_text())
assert r['passed']
names=['ae_geometry','plain_unet','binary_moments','probability_moments','ellipse_inner_selected']
labels=['AE +\ngeometry','Plain\nU-Net','Pixel\nellipse','Weighted\nellipse','Inner\nselected']
fig,axes=plt.subplots(1,2,figsize=(8,3.5),sharey=True)
for ax,seed in zip(axes,(20261006,20261016)):
    rows=[next(a for a in r['experiments'] if a['variant']==n and a['fold_seed']==seed) for n in names]
    x=np.arange(len(rows))
    ax.bar(x-.18,[a['pooled_fitting']['f1'] for a in rows],.36,label='Fitting',color='#AAB7C4')
    bars=ax.bar(x+.18,[a['held_out']['f1'] for a in rows],.36,label='Held-out',color='#356B92')
    ax.bar_label(bars,labels=[f"{a['held_out']['f1']:.3f}" for a in rows],padding=2,fontsize=11)
    ax.set_xticks(x,labels,fontsize=12);ax.set_title(f'Fold seed {seed}',fontsize=12)
    ax.tick_params(axis='y',labelsize=11);ax.set_ylim(0,1.04);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axes[0].set_ylabel('Pooled pixel F1',fontsize=12)
axes[1].legend(loc='lower left',fontsize=11)
fig.tight_layout(pad=.7);fig.savefig(ROOT/'results/figures/round16_ellipse_report.png',dpi=200);plt.close(fig)
