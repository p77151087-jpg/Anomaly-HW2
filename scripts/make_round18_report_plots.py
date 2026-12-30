"""Display-only figures from verified counts and fixed selected cached predictions."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v18 as new
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.check_round17 import independent_mask
import optimize_hw2 as v2

def main():
    v=v2.read(new.OUT/'verification.json');assert v['passed']
    arms=new.ARMS+['inner_selected'];fig,ax=plt.subplots(figsize=(7.1,3.9));x=np.arange(5)
    for k,fs in enumerate(new.base.FOLD_SEEDS):
        rows=[next(r for r in v['experiments'] if r['training_seed']==42 and r['fold_seed']==fs and r['arm']==n) for n in arms]
        values=[r['held_out']['f1'] for r in rows]
        ax.bar(x+(k-.5)*.34,values,width=.34,label=f'Split {fs}')
        for i,y in enumerate(values):ax.text(i+(k-.5)*.42,y+.016,f'{y:.3f}',ha='center',fontsize=11)
        ax.axhline(rows[0]['baseline_f1'],ls='--',lw=1,color='black')
    ax.set_xticks(x,['Perlin exact','Perlin ellipse','Crack exact','Crack ellipse','Inner selected']);ax.tick_params(axis='x',labelrotation=13)
    ax.tick_params(axis='both',labelsize=11)
    ax.set_ylim(0,1);ax.set_ylabel('Held-out pixel F1',fontsize=12);ax.legend(fontsize=11,framealpha=1);fig.tight_layout()
    figures=ROOT/'results/figures';fig.savefig(figures/'round18_ablation_report.png',dpi=200);plt.close(fig)
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r');truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r')
    report=v2.read(new.OUT/f'validation_seed42_{new.base.FOLD_SEEDS[0]}.json')
    fig,axes=plt.subplots(5,4,figsize=(10,12.5))
    for j,i in enumerate(new.base.EXAMPLES):
        f=next(f for f in report['folds'] if i in f['held_out_indices']);sel=f['selections']['inner_selected']
        probability=np.load(new.directory(sel['arm'],42)/f"epoch{sel['epoch']}_prob.npy",mmap_mode='r')[i]
        mask=independent_mask(probability,sel['candidate'])
        for k,item in enumerate([images[i],truth[i],probability,mask]):
            axes[j,k].imshow(item,cmap='magma' if k==2 else 'gray',vmin=0,vmax=1);axes[j,k].set_xticks([]);axes[j,k].set_yticks([])
            for spine in axes[j,k].spines.values():spine.set_visible(False)
        axes[j,0].set_ylabel(f'ID {i}',fontsize=18)
    for k,title in enumerate(['Original','Weak ellipse','Probability','Selected mask']):axes[0,k].set_title(title,fontsize=19)
    fig.tight_layout(pad=.5);fig.savefig(figures/'round18_examples_report.png',dpi=180);plt.close(fig)
    print('Verified round18 figures saved')

if __name__=='__main__':main()
