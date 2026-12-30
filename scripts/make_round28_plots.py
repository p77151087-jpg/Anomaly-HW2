"""Plot measured inpainting normal reconstruction and held-out F1."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v28';OUT=ROOT/'results/figures'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
v=read(DATA/'verification.json');assert v['passed'];fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    h=read(DATA/f'inpaint_seed{seed}/history.json');ep=[r['epoch'] for r in h]
    ax.plot(ep,[r['training_normal_probe']['mse'] for r in h],label='Fit normal probe (32 images)')
    ax.plot(ep,[r['held_normal_probe']['mse'] for r in h],ls='--',label='Held normal probe (32 images)')
    ax.set_title(f'Inpainting AE seed {seed}');ax.set_xlabel('Epoch (fixed checkpoint at20)');ax.set_ylabel('Eight-pass normal reconstruction MSE');ax.set_yscale('log');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'round28_normal_mse.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    for fs in [20261006,20261016]:
        lookup={r['arm']:r for r in v['rows'] if r['training_seed']==seed and r['fold_seed']==fs}
        ax.plot(range(5),[lookup[a]['held_out']['f1'] for a in ['0','1','2','3','primary']],'o-',label=f'Partition {fs}')
    ax.set_xticks(range(5),['Original','MSE control','Inpaint','Inpaint10%','Inner selected'],rotation=22);ax.set_title(f'Inpainting training seed {seed}');ax.set_ylabel('Pooled held-out pixel F1');ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'round28_validation.png',dpi=180);plt.close(fig)
