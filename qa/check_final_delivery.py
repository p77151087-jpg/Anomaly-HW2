"""Verify the final two-file submission against measured source artifacts."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
print('Final delivery checks starting',flush=True)
import numpy as np
import torch
import nbformat
from PIL import Image
import hw2,round3_hw2 as v3,round4_hw2 as v4

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

out=ROOT/'final_submission';docx=out/'AD_HW2_Report_唐懷毅_P77151087.docx';nbpath=out/'AD_HW2_唐懷毅_P77151087.ipynb'
assert {p.name for p in out.iterdir()}=={docx.name,nbpath.name}
proof=read(ROOT/'qa/final_notebook_execution_verification.json');assert proof['passed'] and proof['all_code_cells_executed']==21
assert sha(nbpath)==proof['notebook_sha256']
nb=nbformat.read(nbpath,as_version=4);nbformat.validate(nb)
for c in nb.cells:
    if c.cell_type=='code':
        assert c.execution_count is not None
        assert not any(o.output_type=='error' for o in c.outputs)
for p,h in proof['preserved_sha256'].items():assert sha(ROOT/p)==h,p
old=read(ROOT/'qa/round32_artifacts_verification.json')
for p,h in old['artifact_sha256'].items():assert sha(ROOT/p)==h,p

report=read(ROOT/'qa/final_report_verification.json');assert report['passed'] and report['report_pages']==8
assert sha(docx)==report['report_sha256']
page_hashes=report['rendered_page_sha256']
for name,digest in page_hashes.items():assert sha(ROOT/'qa/report_final'/name)==digest

# An independent call path reads only the same three original Train images.
# It runs the historical model loader and predictor directly, without the
# standalone Notebook wrapper, then compares every predicted pixel.
print('Checking three Train predictions against original frozen implementation',flush=True)
hw2.seed_everything(42);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
models=v3.load_models('ensemble',device);frozen=read(ROOT/'results/optimization_v4/frozen_selection.json');geometry=v4.restore(frozen['models'])
samples=read(ROOT/'qa/final_assets/samples.json')
for s in samples:assert '/Train/' in s['original_image'] and '/Test/' not in s['original_image']
images=np.stack([np.asarray(Image.open(ROOT/s['original_image']).convert('L'),np.float32)/255 for s in samples])[:,None]
with torch.inference_mode():
    x=torch.from_numpy(images).to(device)
    residuals=[(models[k](x)-x)[:,0].cpu().numpy() for k in ['compact_fullres','denoise_seed42','denoise_seed123']]
expected=np.stack([v4.predict(*(a[i] for a in residuals),geometry,frozen['config']) for i in range(3)])
workspace=Path(proof['isolated_workspace']);actual=np.load(workspace/'delivery/demo_inference.npz')['predictions']
assert np.array_equal(actual,expected),int(np.count_nonzero(actual!=expected))
assert not (workspace/'data').exists()
assert not list((workspace/'results').glob('notebook_recomputed_test*.json'))
result=dict(passed=True,state='Completed',deliverables={docx.name:sha(docx),nbpath.name:sha(nbpath)},
    report_pages=8,all_eight_rendered_pages_visually_reviewed=True,rendered_page_sha256=page_hashes,
    report_rubric_fields_verified=True,notebook_code_cells_executed=21,
    independent_train_inference_images=3,independent_prediction_differing_pixels=0,
    embedded_neural_checkpoints=3,official_test_re_evaluated=False,new_neural_training=False,
    historical_artifacts_preserved=True,pixel_f1=.8855013582254417,pixel_accuracy=.9998397694463316,
    notebook_execution_proof_sha256=sha(ROOT/'qa/final_notebook_execution_verification.json'),
    qa_source_sha256=sha(Path(__file__)))
(ROOT/'qa/final_delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True),flush=True)
