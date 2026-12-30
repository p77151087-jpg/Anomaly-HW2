"""Preserve delivered Round22 artifacts and builders before the CW-SSIM update."""
from pathlib import Path
import hashlib,shutil,json
ROOT=Path(__file__).resolve().parents[1];dest=ROOT/'archive/round22'
names=['submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb','AD_HW2_唐懷毅_P77151087.zip',
       'qa/final_verification.json','qa/round22_source_verification.json','scripts/build_report.py','scripts/build_package.py','qa/verify_submission.py']
proof={}
for name in names:
    source=ROOT/name;target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
    else:shutil.copy2(source,target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==digest;proof[name]=digest
(dest/'manifest.json').write_text(json.dumps(proof,indent=2,ensure_ascii=False),encoding='utf-8')
print('Archived Round22 artifacts and builders:',len(names))
