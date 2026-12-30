"""Figures only from measured histories and saved evaluation evidence."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parents[1];d=r/'qa/final_assets';read=lambda p:json.loads(p.read_text(encoding='utf-8'))
e=read(d/'evidence.json')
fig,axes=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
for ax,name,title in zip(axes,['compact_fullres','denoise_seed42','denoise_seed123'],['Compact AE','Denoising AE seed42','Denoising AE seed123']):
    h=read(r/f'results/{name}/history.json')
    if name=='compact_fullres':train=[x['train_objective'] for x in h];held=[x['validation_mse'] for x in h]
    else:train=[x['training_objective'] for x in h];held=[x['validation']['objective'] for x in h]
    ax.plot([x['epoch'] for x in h],train,label='Training objective',color='#777777');ax.plot([x['epoch'] for x in h],held,label='Normal validation objective',color='#2b698a')
    ax.set(title=title,xlabel='Epoch',yscale='log');ax.grid(alpha=.2)
axes[0].set_ylabel('Objective (different definitions across model types)');axes[1].legend(fontsize=7)
fig.savefig(d/'loss_curves.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8.8,3),layout='constrained')
labels=['Pixel threshold','Region ellipse','3 AE + geometry','Normalized geometry'];values=[x['f1'] for x in e['stages']]
bars=ax.bar(labels,values,color=['#a7adb3','#6c95af','#477b9b','#285c7a']);ax.bar_label(bars,fmt='%.4f',padding=3)
ax.axhline(.96,color='#a45034',ls='--',label='DAGMC8 target0.96');ax.set(ylim=(0,1.07),ylabel='Recorded Test pixel F1');ax.legend(loc='upper left',fontsize=8);ax.grid(axis='y',alpha=.15)
fig.savefig(d/'test_progress.png',dpi=180);plt.close(fig)
print('Created final measured-history figures.')
