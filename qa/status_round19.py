"""Read compact training progress without importing Torch or selecting models."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/optimization_v19'
rows=[]
for arm in ['rgb','gray']:
    for seed in [42,123]:
        p=OUT/arm/f'seed{seed}'/'progress.json'
        if not p.exists():continue
        v=json.loads(p.read_text(encoding='utf-8'));h=v['history']
        rows.append(dict(arm=arm,seed=seed,epochs=v['epochs_finished'],steps=v['gradient_steps'],complete=(p.parent/'history.json').exists(),
            last_loss=h[-1]['losses'],normal_validation_mse_checkpoints=[dict(epoch=x['epoch'],mse=x['normal_validation_mse']) for x in h if 'normal_validation_mse' in x]))
print(json.dumps(dict(progress=rows,verified=(OUT/'verification.json').exists()),ensure_ascii=False))
