from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v26';OUT=ROOT/'results/figures'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
v=read(DATA/'verification.json');assert v['passed'];fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    h=read(DATA/f'feature_seed{seed}/history.json');ep=[x['epoch'] for x in h]
    ax.plot(ep,[x['normal_eval_training']['mse'] for x in h],label='Training normals')
    ax.plot(ep,[x['normal_validation']['mse'] for x in h],ls='--',label='Held normal images')
    ax.set_title(f'Feature AE initialization {seed}');ax.set_xlabel('Epoch (fixed checkpoint at 20)');ax.set_ylabel('Standardized feature MSE');ax.set_yscale('log');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'round26_normal_mse.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    for fs in [20261006,20261016]:
        lookup={x['arm']:x for x in v['rows'] if x['training_seed']==seed and x['fold_seed']==fs}
        ax.plot(range(4),[lookup[a]['held_out']['f1'] for a in ['0','1','2','primary']],'o-',label=f'Partition {fs}')
    ax.set_xticks(range(4),['Pixel','Feature10%','Feature100%','Inner selected'],rotation=18);ax.set_title(f'Feature AE initialization {seed}');ax.set_ylabel('Pooled held-out pixel F1');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'round26_validation.png',dpi=180);plt.close(fig)
