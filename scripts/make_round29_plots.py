"""Plot measured held-out F1 and fitting-only effective sample fractions."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'results/optimization_v29';OUT=ROOT/'results/figures'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def main():
    v=read(DATA/'verification.json');assert v['passed']
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True,layout='constrained')
    for ax,seed in zip(axes,[42,123]):
        for arm,label,color in [('0','Uniform','#777777'),('1','Half reweight','#4389b4'),('2','Full reweight','#ce893c'),('primary','Inner selection','#277345')]:
            rows=sorted([r for r in v['rows'] if r['calibration_seed']==seed and r['arm']==arm],key=lambda r:r['fold_seed'])
            ax.plot([0,1],[r['held_out']['f1'] for r in rows],marker='o',label=label,color=color,linestyle='--' if arm=='primary' else '-')
        ax.set_xticks([0,1],['Partition A','Partition B']);ax.set_title(f'Calibration grouping seed {seed}')
        ax.set_ylim(.892,.911);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Held-out pixel F1 (350 reused Train images)');axes[1].legend(loc='upper left',fontsize=9)
    fig.suptitle('Round 29: fixed AE, fitting-only axis reweighting');fig.savefig(OUT/'round29_validation.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True,layout='constrained')
    for ax,seed in zip(axes,[42,123]):
        for partition,label,marker in [(20261006,'A','o'),(20261016,'B','s')]:
            report=read(DATA/f'validation_{seed}_{partition}_2920.json')
            for key,ls in [('inner_bundle',':'),('outer_bundle','-')]:
                ax.plot(range(1,6),[f[key]['effective_sample_fractions'][2] for f in report['folds']],marker=marker,linestyle=ls,label=f'{label} {key.split("_")[0]}')
        ax.axhline(.5,color='#b44949',linestyle='--',label='Minimum gate 0.50')
        ax.set_ylim(.45,1.02);ax.set_xticks(range(1,6));ax.set_xlabel('Outer fold');ax.set_title(f'Calibration grouping seed {seed}');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Effective sample fraction (full reweight)');axes[1].legend(fontsize=9)
    fig.suptitle('Fitting weights retain over 71% effective samples');fig.savefig(OUT/'round29_weight_ess.png',dpi=170);plt.close(fig)
    print('Created measured Round29 plots.')


if __name__=='__main__':main()
