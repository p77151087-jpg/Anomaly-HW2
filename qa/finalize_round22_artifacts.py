"""Bind visual review and measured model verification to delivered artifacts."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
folder=ROOT/'qa/report_v22';layout=read(folder/'layout_verification.json');reviewed=read(folder/'reviewed_pages.json')
assert sorted(map(int,reviewed))==sorted(layout['pages_requiring_visual_review'])
for n,d in reviewed.items():assert sha(folder/f'page-{n}.png')==d
assert sorted(layout['pixel_identical_to_previously_inspected_pages']+list(map(int,reviewed)))==list(range(1,layout['pages']+1))
layout.update(passed=True,visually_reviewed=True,pages_requiring_visual_review=[],new_or_changed_pages_visually_inspected=sorted(map(int,reviewed)),
    docx_sha256=sha(ROOT/'submission/AD_HW2_Report_唐懷毅_P77151087.docx'),pdf_sha256=sha(folder/'report.pdf'),
    render_method='Hidden task-owned read-only Word COM export then bundled PDFium',
    canonical_render_limitation='Bundled render_docx failed; canonical and Word export logs retained in qa. Visual QA performed on actual exported PDF pages.',
    verified_at=datetime.now(timezone.utc).isoformat())
(folder/'layout_verification.json').write_text(json.dumps(layout,indent=2,ensure_ascii=False),encoding='utf-8')
names=['axis_v22.py','scripts/check_round22.py','scripts/run_round22.py','qa/preflight_axis22.py','scripts/build_report.py','scripts/build_report_round22.py',
    'scripts/make_round22_plots.py','scripts/build_package.py','qa/verify_submission.py','qa/archive_round21.py','qa/prepare_artifact_helpers22.py',
    'qa/finalize_round22_artifacts.py','qa/check_notebook_round22.py','qa/render_report22_pdf.py','qa/check_report_v22.py','scripts/render_with_word.ps1']
for n in names:
    if n.endswith('.py'):ast.parse((ROOT/n).read_text(encoding='utf-8'),filename=n)
p=read(ROOT/'results/optimization_v22/input_protocol.json');v=read(ROOT/'results/optimization_v22/verification.json')
assert all(sha(ROOT/n)==d for n,d in {**p['source_sha256'],**p['dependency_sha256']}.items())
assert v['passed'] and not v['official_test_loaded']
proof=dict(passed=True,state='ML and visual QA passed; final submission audit pending',source_sha256={n:sha(ROOT/n) for n in names},
    final_layout_sha256=sha(folder/'layout_verification.json'),input_protocol_sha256=sha(ROOT/'results/optimization_v22/input_protocol.json'),
    experiment_verification_sha256=sha(ROOT/'results/optimization_v22/verification.json'),
    graph_evidence=dict(project='C-e68890e5a4a7e5b088e6a188-Anomaly-HW2',tier=2,generation='2026-10-04T14:11:24Z',
        limitation='Graph contains only two nodes and reports relied paths as freshness=not_tracked. Source reads and runtime checks used instead; no exhaustive graph claims.'),
    prior_artifacts_preserved=read(ROOT/'archive/round21/manifest.json'))
(ROOT/'qa/round22_source_verification.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8')
print('Round22 source and visual QA passed:',layout['pages'],'pages')
