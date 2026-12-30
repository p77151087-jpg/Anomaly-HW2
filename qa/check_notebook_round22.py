"""Test all five byte-restoration cells in memory under LF and CRLF writes."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT/'submission/AD_HW2.ipynb').read_text(encoding='utf-8'))
cells=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
sources={s.split('\n',1)[0].split(' ',1)[1]:s.split('\n',1)[1] for s in cells if s.startswith('%%writefile ')}
checks=[s for s in cells if s.startswith('# Restore exact source bytes after %%writefile')]
assert len(sources)==108 and len(checks)==5
tested=0
for ending in ['\n','\r\n']:
    files={n:s.replace('\n',ending).encode('utf-8') for n,s in sources.items()}
    class VirtualPath:
        def __init__(self,name):self.name=name
        def read_text(self,encoding):return files[self.name].decode(encoding).replace('\r\n','\n')
        def write_bytes(self,raw):files[self.name]=raw
    for s in checks:
        tree=ast.parse(s);tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module=='pathlib')]
        exec(compile(tree,'notebook-byte-restoration','exec'),{'Path':VirtualPath})
    for n,raw in files.items():
        assert raw==(ROOT/n).read_bytes(),n;tested+=1
result=dict(passed=True,embedded_sources=len(sources),restoration_cells=len(checks),lf_and_crlf_cases_verified=tested,
    notebook_sha256=hashlib.sha256((ROOT/'submission/AD_HW2.ipynb').read_bytes()).hexdigest(),no_fixture_files_written=True)
(ROOT/'qa/notebook_round22_bytes_verified.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
