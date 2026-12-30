"""Finalize rendered artifact evidence after original-resolution visual review."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
folder=ROOT/'qa/report_v18'
layout=read(folder/'layout_verification.json')
assert layout['pages']==48
assert layout['pixel_identical_to_previously_inspected_pages']==list(range(2,45))
reviewed={"1":"94a18337834823242dcaa09bc821691e929d6cdc640200d1684aac81f560e013","45":"757b7d8175f48e9b1634fb9691c8cc65f629bf9c9ecb9580c3ff14742313e9d6","46":"80626900a7ad885ca27b2f7758d790c624d1cfcb1c7f1637871f2675caf3fc2c","47":"731a058ba2f76175ea2fa52a1d295f0fd4fd7136bb641d471125608d99480e5e","48":"2f1c46dea27a52eb7fff327a90b69d7c1ca49342e7b54e0e618ea305bc0dd367"}
for number,value in reviewed.items():assert sha(folder/f'page-{number}.png')==value
assert sorted(layout['pixel_identical_to_previously_inspected_pages']+[int(n) for n in reviewed])==list(range(1,49))
layout.update(passed=True,visually_reviewed=True,pages_requiring_visual_review=[],
    new_or_changed_pages_visually_inspected=sorted(int(n) for n in reviewed),
    page_png_sha256={str(n):sha(folder/f'page-{n}.png') for n in range(1,49)},
    docx_sha256=sha(ROOT/'submission/AD_HW2_Report_唐懷毅_P77151087.docx'),
    pdf_sha256=sha(folder/'report.pdf'),
    render_method='Hidden owned read-only Word COM export; bundled PDFium PNG rendering',
    canonical_render_limitation='LibreOffice soffice.exe unavailable; temporary cleanup also raised Windows access denied; used verified Word fallback',
    visual_review='Original-resolution PNG inspection of pages 1 and 45-48; retained pages 2-44 pixel-identical to previously reviewed round17; final label-spacing repair changed only page45',
    verified_at=datetime.now(timezone.utc).isoformat())
(folder/'layout_verification.json').write_text(json.dumps(layout,indent=2,ensure_ascii=False),encoding='utf-8')
proofpath=ROOT/'qa/round18_source_verification.json';proof=read(proofpath)
extra=['scripts/prepare_draem17.py','scripts/render_with_word.ps1','qa/check_notebook_line_endings.py','qa/finalize_round18_artifacts.py']
names=list(dict.fromkeys(list(proof['source_sha256'])+extra))
proof['source_sha256']={n:sha(ROOT/n) for n in names}
for name in names:
    if name.endswith('.py'):ast.parse((ROOT/name).read_text(encoding='utf-8'))
protocol=read(ROOT/'results/optimization_v18/input_protocol.json')
assert all(sha(ROOT/n)==v for n,v in protocol['source_sha256'].items())
verification=read(ROOT/'results/optimization_v18/verification.json');assert verification['passed'] and not verification['official_test_loaded']
proof.update(artifact_sources_state='Executed; final 48-page render visually verified; submission packaging pending final check',
    independent_verification_sha256=sha(ROOT/'results/optimization_v18/verification.json'),
    notebook_line_endings_qa_sha256=sha(ROOT/'qa/notebook_line_endings_verified.json'),
    final_artifact_source_ast_passed=True,final_layout_sha256=sha(folder/'layout_verification.json'))
proofpath.write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(passed=True,report_pages=48,new_pages_inspected=layout['new_or_changed_pages_visually_inspected'],unchanged_pages=len(layout['pixel_identical_to_previously_inspected_pages']))))

