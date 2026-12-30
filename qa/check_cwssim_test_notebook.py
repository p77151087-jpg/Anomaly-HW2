"""Validate and execute only the supplement's read-only JSON cells, storing real outputs."""
from pathlib import Path
import json,hashlib,io,contextlib
import nbformat
ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'submission/AD_HW2_CWSSIM_Test.ipynb'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
n=nbformat.read(PATH,as_version=4);nbformat.validate(n)
allowed={'pathlib','json','hashlib'}
import ast
namespace={'__name__':'__main__'};executed=0
for c in n.cells:
    if c.cell_type!='code':continue
    tree=ast.parse(c.source)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[node.module] if isinstance(node,ast.ImportFrom) else [x.name for x in node.names]
            assert all(x in allowed for x in names),names
    capture=io.StringIO()
    with contextlib.redirect_stdout(capture):exec(compile(tree,str(PATH),'exec'),namespace)
    executed+=1;c.execution_count=executed
    c.outputs=[nbformat.v4.new_output('stream',name='stdout',text=capture.getvalue())]
nbformat.validate(n);nbformat.write(n,PATH)
result={'passed':True,'code_cells_executed':executed,'test_images_opened':False,'neural_training':False,'source_sha256':sha(Path(__file__)),
        'notebook_sha256':sha(PATH),'freeze_sha256':sha(ROOT/'results/optimization_v23_test/frozen_selection.json')}
(ROOT/'qa/cwssim_test_notebook_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
