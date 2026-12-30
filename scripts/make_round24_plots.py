"""Plot common normal MSE and held-out F1; never compare unlike training losses."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/figures';DATA=ROOT/'results/optimization_v24'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
v=read(DATA/'verification.json');assert v['passed'];OUT.mkdir(exist_ok=True)
fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    for name,path,color in [('MSE',ROOT/f'results/optimization_v12/ae_dropout_00_seed{seed}/history.json','#286aa6'),('MSE + SSIM',DATA/f'ssim_seed{seed}/history.json','#b7632d')]:
        h=read(path);ax.plot([x['epoch'] for x in h],[x['normal_validation']['mse'] for x in h],color=color,label=name+' normal validation')
        ax.plot([x['epoch'] for x in h],[x['normal_eval_train_probe']['mse'] for x in h],color=color,ls='--',label=name+' training probe')
    ax.set_title(f'AE initialization {seed}');ax.set_xlabel('Epoch (fixed checkpoint at20)');ax.set_ylabel('Clean eval-mode normal MSE');ax.set_yscale('log');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'round24_normal_mse.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.5,4))
for ax,seed in zip(axes,[42,123]):
    for fs,color in [(20261006,'#286aa6'),(20261016,'#b7632d')]:
        lookup={x['arm']:x for x in v['rows'] if x['training_seed']==seed and x['fold_seed']==fs}
        ax.plot(range(5),[lookup[a]['held_out']['f1'] for a in ['0','1','2','3','primary']],'o-',color=color,label=f'Partition {fs}')
        ax.axhline(lookup['primary']['original_f1'],color=color,ls=':',alpha=.7)
    ax.set_xticks(range(5),['MSE','SSIM loss','SSIM score','Both','Inner selected'],rotation=18);ax.set_title(f'AE initialization {seed}');ax.set_ylabel('Pooled held-out pixel F1');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'round24_validation.png',dpi=180);plt.close(fig)
print('Created two Round24 plots from verified records.')
