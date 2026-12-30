"""Plot verified paired color intervention results, without model selection."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v19
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
v=json.loads((ROOT/'results/optimization_v19/verification.json').read_text(encoding='utf-8'));assert v['passed']
fig,ax=plt.subplots(figsize=(8.4,3.5))
names=['Frozen AE','RGB DRAEM','Gray DRAEM'];colors=['#566b78','#a98058','#40796b'];splits=(20261006,20261016)
for j,fs in enumerate(splits):
    rows={r['arm']:r for r in v['experiments'] if r['training_seed']==42 and r['fold_seed']==fs}
    values=[rows['gray']['baseline_f1'],rows['rgb']['held_out']['f1'],rows['gray']['held_out']['f1']]
    x=np.arange(3)+(j-.5)*.44
    ax.bar(x,values,width=.42,color=colors,alpha=1 if j==0 else .58)
    for k,value in enumerate(values):ax.text(x[k],value+.024,f'{value:.4f}',ha='center',fontsize=11,rotation=0)
ax.set_xticks(np.arange(3),names,fontsize=12);ax.set_ylim(0,1.06);ax.set_ylabel('Held-out pixel F1',fontsize=12)
ax.tick_params(axis='y',labelsize=11);ax.set_title('Opaque: split 20261006   Light: split 20261016',fontsize=11)
fig.tight_layout();out=ROOT/'results/figures/round19_color_report.png';fig.savefig(out,dpi=190);plt.close(fig);print(out)
