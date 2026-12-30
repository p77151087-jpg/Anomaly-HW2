"""Record a pre-outer-metric single-class filter repair, preserving provenance."""
from pathlib import Path
import ast,hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'qa/round23_pre_metric_repair'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
out=ROOT/'results/optimization_v23'
assert not list(out.glob('validation_*.json')) and not list(out.glob('progress_*.json')),'Repair must precede every outer result.'
functions=['pyramid','local_cw','cw_from_pyramids','cw_map','base_score','enrich','fused_score']
def signatures(path):
    nodes=ast.parse(path.read_text(encoding='utf-8')).body
    return {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in nodes if isinstance(n,ast.FunctionDef) and n.name in functions}
if sys.argv[1]=='archive':
    folder.mkdir(parents=True,exist_ok=True)
    p=read(out/'input_protocol.json');names=[*p['source_sha256'],'qa/round23_run.log','results/optimization_v23/input_protocol.json','results/optimization_v23/score_cache.json','.cache/cwssim_v23/normal_inference.json']
    hashes={}
    for name in names:
        target=folder/name;target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists();shutil.copy2(ROOT/name,target);hashes[name]=sha(target)
    (folder/'manifest.json').write_text(json.dumps(dict(sha256=hashes,scoring_function_ast_sha256=signatures(ROOT/'cwssim_v23.py'),no_outer_result_files=True),indent=2),encoding='utf-8')
else:
    m=read(folder/'manifest.json');assert signatures(ROOT/'cwssim_v23.py')==m['scoring_function_ast_sha256']
    old=folder/'results/optimization_v23/input_protocol.json';p=read(old)
    assert all(sha(folder/n)==h for n,h in m['sha256'].items())
    p.update(schema_revision=2,scoring_cache_protocol_sha256=sha(old),source_sha256={n:sha(ROOT/n) for n in p['source_sha256']},
        single_class_filter='If eligible fitting candidates have only one class, constant 0 or1 probability from that class; otherwise original logistic filter. No held labels used. Geometry target and all score settings unchanged.',
        pre_metric_repair=dict(reason='LogisticRegression rejects one-class fitting candidates. Corrected before any outer F1 was evaluated; initial failed source and log preserved.',
            manifest_sha256=sha(folder/'manifest.json'),scoring_function_ast_unchanged=True,no_outer_results_before_repair=True))
    (out/'input_protocol.json').write_text(json.dumps(p,indent=2,ensure_ascii=False),encoding='utf-8')
print('Single-class repair provenance:',sys.argv[1])
