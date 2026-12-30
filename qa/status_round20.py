"""Lightweight progress snapshot without loading CUDA or selecting a model."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'results/optimization_v20';rows=[]
for arm in ['patch_dtd','resize_class8','patch_class8']:
    dest=out/arm/'seed42';path=dest/'progress.json';row=dict(arm=arm,started=path.exists(),finished=(dest/'history.json').exists())
    if path.exists():
        data=json.loads(path.read_text(encoding='utf-8'));row.update(epochs_finished=data['epochs_finished'],gradient_steps=data['gradient_steps'],
            checkpoints=len(list(dest.glob('epoch*_table.json'))))
    rows.append(row)
print(json.dumps(dict(progress=rows,training_gate=(out/'repeat_gate.json').exists(),independent_audit=(out/'verification.json').exists()),ensure_ascii=False))
