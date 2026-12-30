"""Plot completed gradient AE normal probes and nested held-out F1."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v32';OUT=ROOT/'results/figures'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
NAMES=['FP32 MSE','Weak gradient','Strong gradient'];DIRS=['fp32_mse','gradient_weak','gradient_strong'];COLORS=['#777777','#4389b4','#ce893c']


def main():
    v=read(DATA/'summary.json');assert len(v['rows'])==16 and not v['official_test_loaded']
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.4),sharey=True,layout='constrained')
    for ax,seed in zip(axes,[42,123]):
        for j in range(3):
            history=read((ROOT/'results/optimization_v30' if j==0 else DATA)/f'{DIRS[j]}_seed{seed}/history.json')
            assert [r['epoch'] for r in history]==list(range(1,21))
            for key,ls,label in [('normal_training_probe','-','train'),('normal_held_probe','--','held')]:
                ax.plot([r['epoch'] for r in history],[r[key]['mse'] for r in history],color=COLORS[j],linestyle=ls,label=f'{NAMES[j]} {label}')
        ax.set_xlabel('Epoch (fixed final epoch 20)');ax.set_title(f'Training seed {seed}');ax.grid(alpha=.2);ax.set_yscale('log')
    axes[0].set_ylabel('Clean FP32 MSE (first 32 normal images per side)');axes[1].legend(fontsize=8)
    fig.suptitle('Round 32 normal reconstruction probes (diagnostic only)');fig.savefig(OUT/'round32_normal_mse.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.4),sharey=True,layout='constrained')
    for ax,seed in zip(axes,[42,123]):
        for arm,label,color in [('0',NAMES[0],COLORS[0]),('1',NAMES[1],COLORS[1]),('2',NAMES[2],COLORS[2]),('primary','Inner selection','#277345')]:
            rows=sorted([r for r in v['rows'] if r['training_seed']==seed and r['arm']==arm],key=lambda x:x['fold_seed'])
            ax.plot([0,1],[r['held_out']['f1'] for r in rows],marker='o',color=color,label=label,linestyle='--' if arm=='primary' else '-')
        rows=sorted([r for r in v['rows'] if r['training_seed']==seed and r['arm']=='0'],key=lambda x:x['fold_seed'])
        ax.plot([0,1],[r['original_f1'] for r in rows],marker='s',linestyle=':',color='#333333',label='Frozen original')
        ax.set_xticks([0,1],['Partition A','Partition B']);ax.set_title(f'Training seed {seed}');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Held-out pixel F1');axes[1].legend(fontsize=8)
    fig.suptitle('Nested Train validation (same 350 reused images, not Test)');fig.savefig(OUT/'round32_validation.png',dpi=170);plt.close(fig)
    print('Created completed Round32 plots.')


if __name__=='__main__':main()
