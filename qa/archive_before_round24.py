"""Keep the audited fifth-Test delivery recoverable before a validation supplement."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'archive/round23_test'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
proof=json.loads((ROOT/'qa/cwssim_test_artifacts_verification.json').read_text(encoding='utf-8'));assert proof['passed'] and proof['state']=='Completed'
for name,h in proof['artifact_sha256'].items():assert sha(ROOT/name)==h,name
names=['AD_HW2_唐懷毅_P77151087.zip','submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb',
       'submission/AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx','submission/AD_HW2_CWSSIM_Test.ipynb','submission/README.txt','submission/README_CWSSIM_Test.txt',
       'qa/cwssim_test_artifacts_verification.json','qa/cwssim_test_package_manifest.json','qa/cwssim_test_notebook_verification.json',
       'qa/report_cwssim_test/reviewed_pages.json','qa/round23_source_verification.json',
       'scripts/build_cwssim_test_appendix.py','qa/build_cwssim_test_package.py','qa/check_cwssim_test_artifacts.py']
manifest={}
for name in names:
    source=ROOT/name;target=DEST/name;assert ROOT.resolve() in target.resolve().parents
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(target)==sha(source)
    else:shutil.copy2(source,target)
    assert sha(target)==sha(source);manifest[name]=sha(source)
(DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Preserved completed Test delivery:',len(manifest))
