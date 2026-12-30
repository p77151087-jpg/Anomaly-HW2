"""Readable report figures from verified records; no fitting or selection."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]
legacy=ROOT/'.cache/draem17deps'
if legacy.exists():sys.path.insert(0,str(legacy))
# Use the same compatible NumPy before importing frozen prediction helpers.
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
OUT=ROOT/'results/optimization_v17';FIG=ROOT/'results/figures'
def main():
    v=read(OUT/'verification.json');assert v['passed']
    fig,ax=plt.subplots(figsize=(6.2,3.8));x=np.arange(4);width=.35
    names=['AE geometry','DRAEM raw','DRAEM ellipse','Inner selected']
    for j,(fs,color) in enumerate([(20261006,'#3e788e'),(20261016,'#c88a45')]):
        rows={r['variant']:r for r in v['experiments'] if r['training_seed']==42 and r['fold_seed']==fs}
        vals=[rows['draem_raw']['baseline_f1'],*[rows[n]['held_out']['f1'] for n in ['draem_raw','draem_ellipse','draem_inner_selected']]]
        bars=ax.bar(x+(j-.5)*width,vals,width,label=f'Split {fs}',color=color)
        for bar,val in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,val+.018,f'{val:.3f}',ha='center',fontsize=9)
    ax.set_ylim(0,1.04);ax.set_ylabel('Held-out pixel F1',fontsize=12);ax.set_xticks(x,names,rotation=10,fontsize=10)
    ax.tick_params(axis='y',labelsize=10);ax.legend(fontsize=10,loc='upper right');fig.tight_layout();fig.savefig(FIG/'round17_draem_report.png',dpi=220);plt.close(fig)
    history=read(OUT/'seed42/history.json')['history'];epochs=[r['epoch'] for r in history]
    fig,ax=plt.subplots(figsize=(6.2,3.3))
    for j,label in enumerate(['MSE','SSIM loss','Focal loss']):ax.plot(epochs,[r['losses'][j] for r in history],label=label,lw=1.6)
    ax.set_yscale('log');ax.set_xlabel('Epoch',fontsize=12);ax.set_ylabel('Training loss (log scale)',fontsize=12)
    ax.tick_params(labelsize=10);ax.legend(fontsize=10);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(FIG/'round17_learning_report.png',dpi=220);plt.close(fig)
    report=read(OUT/'seed42/validation_20261006.json');images=np.load(ROOT/'.cache/optimization_v2/images.npy',mmap_mode='r');truth=np.load(ROOT/'.cache/optimization_v2/truth.npy',mmap_mode='r')
    sys.path.insert(0,str(ROOT));import draem_v17 as m
    fig,axes=plt.subplots(5,4,figsize=(10,12));probabilities={}
    for row,i in enumerate([0,3,200,225,300]):
        f=next(f for f in report['folds'] if i in f['held_out_indices']);sel=f['selections']['draem_inner_selected'];e=sel['epoch']
        if e not in probabilities:probabilities[e]=np.load(OUT/f'seed42/epoch{e}_prob.npy',mmap_mode='r')
        p=probabilities[e][i]
        for col,a in enumerate([images[i],truth[i],p,m.prediction(p,sel['candidate'])]):
            axes[row,col].imshow(a,cmap='gray' if col!=2 else 'magma',vmin=0,vmax=1);axes[row,col].axis('off')
        axes[row,0].text(-.08,.5,f'ID {i}',transform=axes[row,0].transAxes,ha='right',va='center',rotation=90,fontsize=18)
    for col,label in enumerate(['Original','Weak ellipse','Probability','Selected mask']):axes[0,col].set_title(label,fontsize=19,pad=9)
    fig.tight_layout(pad=.5);fig.savefig(FIG/'round17_examples_report.png',dpi=200);plt.close(fig)
if __name__=='__main__':main()
