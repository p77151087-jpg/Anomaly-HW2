"""Preserve completed Round30 artifacts before extending the submission archive."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'archive/round30';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((ROOT/'qa/round30_artifacts_verification.json').read_text(encoding='utf-8'));assert proof['passed'] and proof['state']=='Completed'
for n,h in proof['artifact_sha256'].items():assert sha(ROOT/n)==h,n
names=list(json.loads((ROOT/'archive/round29/manifest.json').read_text(encoding='utf-8')))
names += ['submission/AD_HW2_Contractive_AE_唐懷毅_P77151087.docx','submission/AD_HW2_Contractive_AE.ipynb','submission/README_Contractive_AE.txt',
 'qa/round30_artifacts_verification.json','qa/round30_package_manifest.json','qa/round30_notebook_verification.json','qa/report_v30/reviewed_pages.json',
 'scripts/build_round30_supplement.py','scripts/make_round30_plots.py','qa/build_round30_package.py','qa/check_round30_artifacts.py']
manifest={}
for n in names:
    source=ROOT/n;target=DEST/n;assert ROOT.resolve() in target.resolve().parents;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(target)==sha(source)
    else:shutil.copy2(source,target)
    assert sha(target)==sha(source);manifest[n]=sha(source)
(DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print('Preserved Round30:',len(manifest))
