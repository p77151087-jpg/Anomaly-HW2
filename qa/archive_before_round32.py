"""Preserve completed Round31 artifacts before extending the submission archive."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'archive/round31';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((ROOT/'qa/round31_artifacts_verification.json').read_text(encoding='utf-8'));assert proof['passed'] and proof['state']=='Completed'
for n,h in proof['artifact_sha256'].items():assert sha(ROOT/n)==h,n
names=list(json.loads((ROOT/'archive/round30/manifest.json').read_text(encoding='utf-8')))
names += ['submission/AD_HW2_VAE_唐懷毅_P77151087.docx','submission/AD_HW2_VAE.ipynb','submission/README_VAE.txt',
 'qa/round31_artifacts_verification.json','qa/round31_package_manifest.json','qa/round31_notebook_verification.json','qa/report_v31/reviewed_pages.json',
 'scripts/build_round31_supplement.py','scripts/make_round31_plots.py','qa/build_round31_package.py','qa/check_round31_artifacts.py']
manifest={}
for n in names:
    source=ROOT/n;target=DEST/n;assert ROOT.resolve() in target.resolve().parents;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(target)==sha(source)
    else:shutil.copy2(source,target)
    assert sha(target)==sha(source);manifest[n]=sha(source)
(DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print('Preserved Round31:',len(manifest))
