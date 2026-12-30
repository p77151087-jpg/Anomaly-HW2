"""Record bounded exact-source fallback and frozen protocol digests."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
names=['draem_v20.py','width_v21.py','scripts/check_round20.py','scripts/check_round21.py','scripts/run_round20.py','scripts/run_round21.py','qa/preflight_draem20.py',
    'scripts/check_round20_layout.py','scripts/run_round20_layout.py','qa/round20_stitch_probe.py',
    'scripts/build_package.py','scripts/build_report.py','scripts/build_report_round20_21.py','scripts/make_round20_21_plots.py','qa/archive_round19.py',
    'qa/render_report21_pdf.py','qa/check_report_v21.py','qa/check_notebook_round21.py','qa/verify_sources_round20_21.py','qa/verify_submission.py']
proof={}
for n in names:ast.parse((ROOT/n).read_text(encoding='utf-8'),filename=n);proof[n]=sha(ROOT/n)
for v in [20,21]:
    protocol=read(ROOT/f'results/optimization_v{v}/input_protocol.json')
    for n,d in {**protocol['source_sha256'],**protocol['dependency_sha256']}.items():assert sha(ROOT/n)==d,n
result=dict(passed=True,source_sha256=proof,ast_passed=True,frozen_ml_source_digests_passed=True,graph_project='C-e68890e5a4a7e5b088e6a188-Anomaly-HW2',
    graph_tier=2,graph_generation_confirmed=False,graph_queries='index_status, search_graph, check_index_coverage all returned Transport closed',
    fallback='Exact bounded source reads, source/dataset/runtime preflight, independent dense masks and held fold audits; no exhaustive graph claim',
    state='Training/audit or artifact work in progress',verified_at=datetime.now(timezone.utc).isoformat())
(ROOT/'qa/round20_21_source_verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(dict(passed=True,source_files=len(names))))
