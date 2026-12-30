"""Preserve the completed Round25 deliverables before the feature supplement."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'archive/round25'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((ROOT/'qa/round25_artifacts_verification.json').read_text(encoding='utf-8'));assert proof['passed'] and proof['state']=='Completed'
for n,h in proof['artifact_sha256'].items():assert sha(ROOT/n)==h,n
names=['AD_HW2_唐懷毅_P77151087.zip','submission/AD_HW2_Report_唐懷毅_P77151087.docx','submission/AD_HW2.ipynb',
 'submission/AD_HW2_CWSSIM_Test_唐懷毅_P77151087.docx','submission/AD_HW2_CWSSIM_Test.ipynb',
 'submission/AD_HW2_SSIM_AE_唐懷毅_P77151087.docx','submission/AD_HW2_SSIM_AE.ipynb',
 'submission/AD_HW2_FFL_AE_唐懷毅_P77151087.docx','submission/AD_HW2_FFL_AE.ipynb','submission/README.txt','submission/README_FFL_AE.txt',
 'qa/round25_artifacts_verification.json','qa/round25_package_manifest.json','qa/round25_notebook_verification.json','qa/report_v25/reviewed_pages.json',
 'scripts/build_round25_supplement.py','scripts/make_round25_plots.py','qa/build_round25_package.py','qa/check_round25_artifacts.py']
manifest={}
for n in names:
    source=ROOT/n;target=DEST/n;assert ROOT.resolve() in target.resolve().parents;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(target)==sha(source)
    else:shutil.copy2(source,target)
    assert sha(target)==sha(source);manifest[n]=sha(source)
(DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print('Preserved Round25:',len(manifest))
