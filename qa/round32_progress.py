"""Compact read-only status for the known fixed experiment paths."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1];d=root/'results/optimization_v32';read=lambda p:json.loads(p.read_text(encoding='utf-8'))
for seed in [42,123]:
    for name in ['gradient_weak','gradient_strong']:
        folder=d/f'{name}_seed{seed}'
        if (folder/'training_result.json').exists():
            result=read(folder/'training_result.json');print(seed,name,'completed','MSE gap',result['eval_normal_mse_gap_ratio'],'gradient gap',result['held_gradient_diagnostics']['gradient_loss']/result['diagnostics']['gradient_loss']-1)
        elif (folder/'history.json').exists():print(seed,name,'epoch',len(read(folder/'history.json')))
    for fs in [20261006,20261016]:
        p=d/f'validation_{seed}_{fs}_3220.json'
        if not p.exists():continue
        report=read(p);aggregate={j:[0]*4 for j in ['original','primary',0,1,2]};selected=[]
        for fold in report['folds']:
            selected.append(fold['selected_index'])
            for key,target in aggregate.items():
                values=fold['original_counts'] if key=='original' else fold['candidates'][fold['selected_index'] if key=='primary' else key]['held_out_counts']
                for row in values:
                    for k,v in enumerate(row):target[k]+=v
        f1=lambda a:2*a[0]/(2*a[0]+a[1]+a[2])
        print(seed,fs,'F1',json.dumps({str(k):f1(v) for k,v in aggregate.items()}),'selected',selected)
