"""Compact read-only training status without importing ML libraries."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]/'results/optimization_v18'
for name in ['perlin_exact','perlin_ellipse','crack_exact','crack_ellipse']:
    p=root/name/'seed42/progress.json'
    if p.exists():
        r=json.loads(p.read_text(encoding='utf-8'));last=r['history'][-1]
        print(json.dumps(dict(arm=name,epoch=r['epochs_finished'],steps=r['gradient_steps'],loss=last['losses'],normal_held_mse=last.get('normal_validation_mse'),complete=(p.parent/'history.json').exists())))
