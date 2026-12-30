"""Run the readable submission in a clean folder with only ordinary resources."""
from pathlib import Path
import os,json,hashlib,sys,zipfile,ast
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'final_submission/AD_HW2_唐懷毅_P77151087.ipynb'
SCRATCH=ROOT/'qa/coursework_execution_20261022'
SCRATCH.mkdir(exist_ok=True)
MODEL_ZIP=ROOT/'delivery_resources/HW2_模型與結果.zip'

def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

preserve=['results/optimization_v4/test.json','final_submission/AD_HW2_Report_唐懷毅_P77151087.docx',
          'results/compact_fullres/best.pt','results/denoise_seed42/best.pt','results/denoise_seed123/best.pt',
          'AD_HW2_唐懷毅_P77151087.zip']
before={name:sha(ROOT/name) for name in preserve}
with zipfile.ZipFile(MODEL_ZIP) as z:
    assert z.testzip() is None
    for name in z.namelist():assert (SCRATCH/name).resolve().is_relative_to(SCRATCH.resolve())
    z.extractall(SCRATCH)

n=nbformat.read(PATH,as_version=4);nbformat.validate(n)
code=[c for c in n.cells if c.cell_type=='code'];text='\n'.join(c.source for c in n.cells)
for forbidden in ['BUNDLE_BASE64','SHA256','%%writefile','0.96','addaudithook','base64','frozen_selection','optimization_v32']:
    assert forbidden not in text,forbidden
assert len(text)<60000
assert 'TRAIN_AGAIN = False' in text and 'RECALCULATE_TEST = False' in text
for c in code:ast.parse(c.source)

# The audit guard and parity evidence exist only in QA, outside the submitted
# notebook. The notebook itself remains normal model/training/evaluation code.
guard=nbformat.v4.new_code_cell('''import sys
def qa_guard(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes)):
        p = str(args[0]).replace(chr(92), '/').lower()
        if '/data/class8/test/' in p:
            raise RuntimeError('QA blocked access to official Test images')
sys.addaudithook(qa_guard)
''')
last=nbformat.v4.new_code_cell('''np.savez_compressed('qa_predictions.npz', predictions=example_predictions,
    scores=example_scores, images=example_images)
with open('qa_summary.json', 'w', encoding='utf-8') as f:
    json.dump({'accuracy': float(accuracy), 'f1': float(f1), 'training': TRAIN_AGAIN,
               'test_recomputed': RECALCULATE_TEST,
               'model_parameters': {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}}, f)
''')
n.cells.insert(0,guard);n.cells.append(last)
kroot=ROOT/'qa/coursework_kernel_20261022';kd=kroot/'kernels/hw2_coursework';kd.mkdir(parents=True,exist_ok=True)
(kd/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='HW2 coursework QA',language='python')),encoding='utf-8')
os.environ['JUPYTER_PATH']=str(kroot)
os.environ['PYTHONIOENCODING']='utf-8'
def progress(cell,cell_index,**kwargs):print(f'Executing cell {cell_index+1}/{len(n.cells)}',flush=True)
NotebookClient(n,timeout=300,kernel_name='hw2_coursework',resources={'metadata':{'path':str(SCRATCH)}},on_cell_start=progress).execute()
n.cells=n.cells[1:-1]
assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in n.cells if c.cell_type=='code')
summary=json.loads((SCRATCH/'qa_summary.json').read_text(encoding='utf-8'))
assert summary['training'] is False and summary['test_recomputed'] is False
assert abs(summary['accuracy']-.9998397694463316)<1e-12 and abs(summary['f1']-.8855013582254417)<1e-12
for name,h in before.items():assert sha(ROOT/name)==h,name
nbformat.write(n,PATH)
report=dict(passed=True,stage='executed',notebook_sha256=sha(PATH),notebook_cells=len(n.cells),
    code_cells=len(code),resource_zip_sha256=sha(MODEL_ZIP),resource_files=len(list(SCRATCH.rglob('best.pt'))),
    source_characters=len(text),test_images_access_blocked_during_qa=True,old_artifacts_preserved=before,
    source_sha256=sha(Path(__file__)),**summary)
(ROOT/'qa/coursework_execution_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True),flush=True)
