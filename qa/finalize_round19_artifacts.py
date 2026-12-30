"""Finalize artifact QA only after every changed PNG was visually reviewed."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
folder=ROOT/'qa/report_v19';layout=read(folder/'layout_verification.json')
reviewed=read(folder/'reviewed_pages.json')
assert sorted(map(int,reviewed))==sorted(layout['pages_requiring_visual_review'])
for number,value in reviewed.items():assert sha(folder/f'page-{number}.png')==value
all_pages=layout['pixel_identical_to_previously_inspected_pages']+list(map(int,reviewed))
assert sorted(all_pages)==list(range(1,layout['pages']+1))
layout.update(passed=True,visually_reviewed=True,pages_requiring_visual_review=[],
    new_or_changed_pages_visually_inspected=sorted(map(int,reviewed)),
    docx_sha256=sha(ROOT/'submission/AD_HW2_Report_唐懷毅_P77151087.docx'),pdf_sha256=sha(folder/'report.pdf'),
    render_method='Hidden owned read-only Word COM export; bundled PDFium PNG rendering',
    canonical_render_limitation='Bundled render_docx attempted; packaged LibreOffice unavailable; Word fallback used.',
    visual_review='Changed pages viewed at original image resolution; retained pages pixel-identical to previously inspected round18.',
    verified_at=datetime.now(timezone.utc).isoformat())
(folder/'layout_verification.json').write_text(json.dumps(layout,indent=2,ensure_ascii=False),encoding='utf-8')
proofpath=ROOT/'qa/round19_source_verification.json';proof=read(proofpath)
extra=['qa/finalize_round19_artifacts.py','qa/check_notebook_line_endings.py','qa/status_round19.py',
       'qa/render_report19_pdf.py','qa/check_report_v19.py','scripts/render_with_word.ps1']
names=list(dict.fromkeys(list(proof['source_sha256'])+extra))
proof['source_sha256']={name:sha(ROOT/name) for name in names}
for name in names:
    if name.endswith('.py'):ast.parse((ROOT/name).read_text(encoding='utf-8'),filename=name)
protocol=read(ROOT/'results/optimization_v19/input_protocol.json')
assert all(sha(ROOT/name)==value for name,value in protocol['source_sha256'].items())
v=read(ROOT/'results/optimization_v19/verification.json');assert v['passed'] and not v['official_test_loaded']
proof.update(artifact_sources_state='Rendered and visually verified; final archive verification pending',
    independent_verification_sha256=sha(ROOT/'results/optimization_v19/verification.json'),
    notebook_line_endings_qa_sha256=sha(ROOT/'qa/notebook_line_endings_verified.json'),
    final_layout_sha256=sha(folder/'layout_verification.json'),final_artifact_source_ast_passed=True)
proofpath.write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(passed=True,report_pages=layout['pages'],changed_pages_inspected=layout['new_or_changed_pages_visually_inspected'])))
