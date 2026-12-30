"""Execute only read-only result cells and retain genuine stdout in the supplement."""
from pathlib import Path
import ast,contextlib,io,json,hashlib
import nbformat
ROOT=Path(__file__).resolve().parents[1];PATH=ROOT/'submission/AD_HW2_SSIM_AE.ipynb'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
n=nbformat.read(PATH,as_version=4);nbformat.validate(n);namespace={'__name__':'__main__'};count=0
for c in n.cells:
    if c.cell_type!='code':continue
    tree=ast.parse(c.source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[node.module] if isinstance(node,ast.ImportFrom) else [x.name for x in node.names]
            assert set(names)<={'pathlib','json','hashlib'}
    capture=io.StringIO()
    with contextlib.redirect_stdout(capture):exec(compile(tree,str(PATH),'exec'),namespace)
    count+=1;c.execution_count=count;c.outputs=[nbformat.v4.new_output('stream',name='stdout',text=capture.getvalue())]
nbformat.validate(n);nbformat.write(n,PATH)
p=dict(passed=True,code_cells_executed=count,neural_training=False,official_test_loaded=False,notebook_sha256=sha(PATH),
       source_sha256=sha(Path(__file__)),experiment_verification_sha256=sha(ROOT/'results/optimization_v24/verification.json'))
(ROOT/'qa/round24_notebook_verification.json').write_text(json.dumps(p,indent=2),encoding='utf-8');print(json.dumps(p))
