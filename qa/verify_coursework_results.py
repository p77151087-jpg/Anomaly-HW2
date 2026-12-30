"""Confirm that the simplified presentation preserves the actual model results."""
from pathlib import Path
import json,hashlib,base64
import numpy as np
import nbformat

root=Path(__file__).resolve().parents[1]
proof=json.loads((root/'qa/coursework_execution_verification.json').read_text(encoding='utf-8'))
assert proof['passed']
path=root/'final_submission/AD_HW2_唐懷毅_P77151087.ipynb'
assert hashlib.sha256(path.read_bytes()).hexdigest()==proof['notebook_sha256']
new=np.load(root/'qa/coursework_execution_20261022/qa_predictions.npz')
old=np.load(root/'qa/final_nb_execution/hw2_final_workspace/delivery/demo_inference.npz')
assert np.array_equal(new['predictions'],old['predictions'])
old_proof=json.loads((root/'archive/final_before_readable_20261022/final_delivery_verification.json').read_text(encoding='utf-8'))
assert old_proof['passed'] and old_proof['independent_prediction_differing_pixels']==0
archived=root/'archive/final_before_readable_20261022'/path.name
assert hashlib.sha256(archived.read_bytes()).hexdigest()==old_proof['deliverables'][path.name]
n=nbformat.read(path,as_version=4)
all_text='\n'.join(c.source for c in n.cells)
for c in n.cells:
    if c.cell_type=='code':
        for o in c.outputs:
            all_text+='\n'+str(o.get('text',''))
            all_text+='\n'+str(o.get('data',{}).get('text/plain',''))
assert '0.96' not in all_text
assert 'BUNDLE_BASE64' not in all_text
assert n.cells[-1].cell_type=='markdown' and 'Accuracy' in n.cells[-1].source and 'F1-score' in n.cells[-1].source
assert len(n.cells[-1].source)<500
images=root/'qa/coursework_figures_20261022';images.mkdir(exist_ok=True)
count=0
for c in n.cells:
    if c.cell_type=='code':
        for o in c.outputs:
            data=o.get('data',{}).get('image/png')
            if data:
                count+=1;(images/f'figure-{count}.png').write_bytes(base64.b64decode(data))
assert count==2
proof.update(stage='predictions_verified',independent_train_prediction_images=3,
             differing_prediction_pixels=0,notebook_bytes=path.stat().st_size,
             removed_encoded_weights=True,removed_target_comparison=True,
             figures_to_review=count)
(root/'qa/coursework_delivery_verification.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print('All checks passed. Code cells:',proof['code_cells'],'Bytes:',path.stat().st_size,'Differing pixels: 0')
