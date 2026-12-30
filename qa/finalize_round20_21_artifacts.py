"""Finalize layout/source proof only after changed pages have been inspected."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
folder=ROOT/'qa/report_v21';layout=read(folder/'layout_verification.json');reviewed=read(folder/'reviewed_pages.json')
assert sorted(map(int,reviewed))==sorted(layout['pages_requiring_visual_review'])
for n,d in reviewed.items():assert sha(folder/f'page-{n}.png')==d
assert sorted(layout['pixel_identical_to_previously_inspected_pages']+list(map(int,reviewed)))==list(range(1,layout['pages']+1))
layout.update(passed=True,visually_reviewed=True,pages_requiring_visual_review=[],new_or_changed_pages_visually_inspected=sorted(map(int,reviewed)),
    docx_sha256=sha(ROOT/'submission/AD_HW2_Report_唐懷毅_P77151087.docx'),pdf_sha256=sha(folder/'report.pdf'),
    render_method='Hidden task-owned read-only Word COM export then bundled PDFium',
    canonical_render_limitation='Bundled render_docx failed with WinError 5 during sandbox temporary cleanup; soffice not found on PATH or the standard installation path; logs preserved and Word fallback inspected',
    verified_at=datetime.now(timezone.utc).isoformat())
(folder/'layout_verification.json').write_text(json.dumps(layout,indent=2,ensure_ascii=False),encoding='utf-8')
proofpath=ROOT/'qa/round20_21_source_verification.json';proof=read(proofpath)
extra=['qa/finalize_round20_21_artifacts.py','qa/check_notebook_round21.py','qa/render_report21_pdf.py','qa/check_report_v21.py','scripts/render_with_word.ps1']
names=list(dict.fromkeys(list(proof['source_sha256'])+extra))
for n in names:
    if n.endswith('.py'):ast.parse((ROOT/n).read_text(encoding='utf-8'),filename=n)
proof['source_sha256']={n:sha(ROOT/n) for n in names}
for v in [20,21]:
    p=read(ROOT/f'results/optimization_v{v}/input_protocol.json')
    assert all(sha(ROOT/n)==d for n,d in p['source_sha256'].items())
    verified=read(ROOT/f'results/optimization_v{v}/verification.json');assert verified['passed'] and not verified['official_test_loaded']
proof.update(state='Independent ML audits and report visual QA passed; final submission audit pending',final_layout_sha256=sha(folder/'layout_verification.json'),
    experiment_verification_sha256={str(v):sha(ROOT/f'results/optimization_v{v}/verification.json') for v in [20,21]})
proofpath.write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(dict(passed=True,report_pages=layout['pages'])))
