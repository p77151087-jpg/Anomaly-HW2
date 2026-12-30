"""Preserve the completed validation delivery before adding authorized Test evidence."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'archive/round23'
names=['submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb','AD_HW2_唐懷毅_P77151087.zip',
       'qa/final_verification.json','qa/round23_source_verification.json','qa/notebook_round23_bytes_verified.json',
       'qa/report_v23/layout_verification.json','qa/report_v23/reviewed_pages.json',
       'scripts/build_report.py','scripts/build_report_round23.py','scripts/build_package.py','qa/verify_submission.py']
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
proof=json.loads((ROOT/'qa/round23_source_verification.json').read_text(encoding='utf-8'))
assert proof['passed'] and proof['state']=='Completed'
for name,digest in proof['artifact_sha256'].items():assert sha(ROOT/name)==digest,name
manifest={}
for name in names:
    source=ROOT/name;target=DEST/name
    assert ROOT.resolve() in target.resolve().parents
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(target)==sha(source),name
    else:shutil.copy2(source,target)
    assert sha(target)==sha(source);manifest[name]=sha(source)
(DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Preserved completed Round23 artifacts:',len(manifest))
