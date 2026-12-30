"""Scientific plots from the independent Round27 verification only."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v27';OUT=ROOT/'results/figures'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
v=read(DATA/'verification.json');assert v['passed'];fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    r=read(DATA/f'score_{seed}.json')
    ax.bar(['Fit LOO maps','Held normal maps'],[r['fit_loo_mean'],r['held_normal_mean']],color=['#4778a6','#78a388'])
    ax.set_ylabel('Mean standardized nearest RMS distance');ax.set_title(f'Memory seed {seed}; gap {r["normal_distance_gap_ratio"]:.2%}')
    ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'round27_normal_distance.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    for fs in [20261006,20261016]:
        lookup={r['arm']:r for r in v['rows'] if r['bank_seed']==seed and r['fold_seed']==fs}
        ax.plot(range(4),[lookup[a]['held_out']['f1'] for a in ['0','1','2','primary']],'o-',label=f'Partition {fs}')
    ax.set_xticks(range(4),['Pixel','Memory10%','Memory100%','Inner selected'],rotation=18);ax.set_title(f'Memory sampling seed {seed}');ax.set_ylabel('Pooled held-out pixel F1');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'round27_validation.png',dpi=180);plt.close(fig)
