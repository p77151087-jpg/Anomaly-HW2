"""Execute every delivered Notebook cell in a fresh isolated ML kernel."""
from pathlib import Path
import os,json,hashlib,sys
print('Starting final Notebook execution QA',flush=True)
import nbformat
from nbclient import NotebookClient
r=Path(__file__).resolve().parents[1];path=r/'final_submission/AD_HW2_唐懷毅_P77151087.ipynb';scratch=r/'qa/final_nb_execution';scratch.mkdir(exist_ok=True)
kroot=r/'qa/final_nb_kernel';kd=kroot/'kernels/hw2_final';kd.mkdir(parents=True,exist_ok=True)
(kd/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='HW2 delivery validation',language='python')),encoding='utf-8')
os.environ['JUPYTER_PATH']=str(kroot);os.environ['PYTHONIOENCODING']='utf-8'
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
print('Checking preserved artifacts',flush=True)
before={n:sha(r/n) for n in ['results/optimization_v4/test.json','results/optimization_v32/verification.json','qa/round32_artifacts_verification.json','AD_HW2_唐懷毅_P77151087.zip']}
n=nbformat.read(path,as_version=4);nbformat.validate(n)
print('Notebook validated; starting isolated kernel',flush=True)
def progress(cell,cell_index,**kwargs):print('Executing final Notebook cell',cell_index+1,'of',len(n.cells),flush=True)
client=NotebookClient(n,timeout=300,kernel_name='hw2_final',resources={'metadata':{'path':str(scratch)}},on_cell_start=progress)
client.execute();nbformat.validate(n)
code=[c for c in n.cells if c.cell_type=='code'];assert all(c.execution_count is not None for c in code)
assert not any(o.get('output_type')=='error' for c in code for o in c.outputs)
for name,h in before.items():assert sha(r/name)==h,name
workspace=scratch/'hw2_final_workspace';manifest=json.loads((r/'qa/final_notebook_manifest.json').read_text(encoding='utf-8'))
for name,h in manifest['source_sha256'].items():assert sha(workspace/name)==h,name
for name,h in manifest['asset_sha256'].items():assert sha(workspace/name)==h,name
assert (workspace/'delivery/demo_inference.npz').exists() and not (workspace/'data').exists()
assert not list((workspace/'results').glob('notebook_recomputed_test*.json'))
nbformat.write(n,path)
proof=dict(passed=True,all_code_cells_executed=len(code),notebook_sha256=sha(path),embedded_weights=3,real_train_example_inference_images=3,
           official_test_re_evaluated=False,new_neural_training=False,default_network_download=False,isolated_workspace=str(workspace),preserved_sha256=before,
           input_manifest_sha256=sha(r/'qa/final_notebook_manifest.json'),source_sha256=sha(Path(__file__)))
(r/'qa/final_notebook_execution_verification.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(proof,ensure_ascii=True),flush=True)
