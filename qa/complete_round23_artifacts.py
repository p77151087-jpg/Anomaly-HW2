"""Close the artifact proof after the final submission auditor exits successfully."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
path=ROOT/'qa/round23_source_verification.json';proof=read(path)
assert proof['state']=='ML and visual QA passed; final submission audit pending'
for n,h in proof['source_sha256'].items():assert sha(ROOT/n)==h,n
qa=read(ROOT/'qa/final_verification.json');v=read(ROOT/'results/optimization_v23/verification.json')
assert qa['round23_adopted']==v['adopt_candidate'] and not v['adopt_candidate']
assert qa['round23_held_predictions_verified']==3500 and qa['docx_pages_rendered']==57
assert qa['embedded_sources_verified']==113 and qa['round23_normalizer_and_fixed_weights_verified']
assert read(ROOT/'qa/report_v23/layout_verification.json')['passed']
assert sha(ROOT/'results/optimization_v23/verification.json')==proof['experiment_verification_sha256']
for n,h in proof['prior_artifacts_preserved'].items():assert sha(ROOT/'archive/round22'/n)==h,n
names=['submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb','AD_HW2_唐懷毅_P77151087.zip']
proof['source_sha256'][Path(__file__).relative_to(ROOT).as_posix()]=sha(Path(__file__))
proof.update(state='Completed',completed_at=datetime.now(timezone.utc).isoformat(),final_submission_audit_exit_code=0,
    final_verification_sha256=sha(ROOT/'qa/final_verification.json'),artifact_sha256={n:sha(ROOT/n) for n in names})
path.write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(state='Completed',adopt=False,pages=57,notebook_sources=113,archive_files=qa['archive_files'],archive_mb=(ROOT/names[-1]).stat().st_size/1024**2)))
