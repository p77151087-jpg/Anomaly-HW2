"""Verify source restoration for both LF and CRLF without altering ML files."""
from pathlib import Path
import ast,hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from build_package import code,exact_source_line_endings

notebook=json.loads((ROOT/'submission/AD_HW2.ipynb').read_text(encoding='utf-8'))
names=[]
for cell in notebook['cells']:
    text=''.join(cell['source'])
    if cell['cell_type']=='code' and text.startswith('%%writefile '):
        names.append(text.split('\n',1)[0].split(' ',1)[1])
names=list(dict.fromkeys(names+['draem_v18.py','scripts/check_round18.py','scripts/run_round18.py','qa/preflight_draem18.py']))
raw={name:(ROOT/name).read_bytes() for name in names}
cells=[code('%%writefile '+name+'\n'+(ROOT/name).read_text(encoding='utf-8')) for name in names]
restore=''.join(exact_source_line_endings(cells)['source'])
ast.parse(restore)
for style,ending in [('lf','\n'),('crlf','\r\n')]:
    destination=ROOT/'qa/line_ending_cases'/style
    destination.mkdir(parents=True,exist_ok=True)
    for name in names:
        p=destination/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes((ROOT/name).read_text(encoding='utf-8').replace('\n',ending).encode('utf-8'))
    previous=Path.cwd()
    try:
        os.chdir(destination);exec(compile(restore,'line_ending_restore','exec'),{})
    finally:os.chdir(previous)
    assert all((destination/name).read_bytes()==raw[name] for name in names),style
assert all((ROOT/name).read_bytes()==raw[name] for name in names)
for name in ['scripts/build_package.py','qa/verify_submission.py','qa/check_notebook_line_endings.py']:
    ast.parse((ROOT/name).read_text(encoding='utf-8'))
result=dict(passed=True,files=len(names),platform_line_endings=['LF','CRLF'],original_sources_unchanged=True,
    source_sha256={name:hashlib.sha256(raw[name]).hexdigest() for name in names},official_test_loaded=False)
(ROOT/'qa/notebook_line_endings_verified.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}))
