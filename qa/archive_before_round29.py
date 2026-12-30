"""Preserve completed Round28 artifacts before extending the submission archive."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'archive/round28';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((ROOT/'qa/round28_artifacts_verification.json').read_text(encoding='utf-8'));assert proof['passed'] and proof['state']=='Completed'
for n,h in proof['artifact_sha256'].items():assert sha(ROOT/n)==h,n
names=list(json.loads((ROOT/'archive/round27/manifest.json').read_text(encoding='utf-8')))
names += ['submission/AD_HW2_Inpaint_AE_唐懷毅_P77151087.docx','submission/AD_HW2_Inpaint_AE.ipynb','submission/README_Inpaint_AE.txt',
 'qa/round28_artifacts_verification.json','qa/round28_package_manifest.json','qa/round28_notebook_verification.json','qa/report_v28/reviewed_pages.json',
 'scripts/build_round28_supplement.py','scripts/make_round28_plots.py','qa/build_round28_package.py','qa/check_round28_artifacts.py']
manifest={}
for n in names:
    source=ROOT/n;target=DEST/n;assert ROOT.resolve() in target.resolve().parents;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(target)==sha(source)
    else:shutil.copy2(source,target)
    assert sha(target)==sha(source);manifest[n]=sha(source)
(DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print('Preserved Round28:',len(manifest))
