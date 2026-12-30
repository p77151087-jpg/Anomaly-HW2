"""Compact read-only status for fixed known experiment paths."""
from pathlib import Path
import json
r=Path(__file__).resolve().parents[1]/'results/optimization_v31';read=lambda p:json.loads(p.read_text(encoding='utf-8'))
for seed in [42,123]:
    for name in ['spatial_ae','vae_weak','vae_strong']:
        d=r/f'{name}_seed{seed}'
        if (d/'training_result.json').exists():
            v=read(d/'training_result.json');print(seed,name,'completed',v['eval_normal_mse_gap_ratio'],v['diagnostics'])
        elif (d/'history.json').exists():print(seed,name,'epoch',len(read(d/'history.json')))
    for fold in [20261006,20261016]:
        p=r/f'validation_{seed}_{fold}_3120.json'
        if p.exists():
            v=read(p);c=[0]*4;o=[0]*4;b=[0]*4;selected=[]
            for f in v['folds']:
                selected.append(f['selected_index'])
                for counts,target in [(f['candidates'][f['selected_index']]['held_out_counts'],c),(f['candidates'][0]['held_out_counts'],b),(f['original_counts'],o)]:
                    for row in counts:
                        for k,n in enumerate(row):target[k]+=n
            f1=lambda a:2*a[0]/(2*a[0]+a[1]+a[2])
            print(seed,fold,'F1 primary/matched/original:',f1(c),f1(b),f1(o),'selected',selected)
