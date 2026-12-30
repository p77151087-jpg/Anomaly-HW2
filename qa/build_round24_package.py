"""Extend the preserved fifth-Test ZIP with the verified SSIM validation supplement."""
from pathlib import Path
import json,hashlib,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';OLD=ROOT/'archive/round23_test/AD_HW2_唐懷毅_P77151087.zip'
DEST=ROOT/'AD_HW2_唐懷毅_P77151087.zip';TEMP=ROOT/'round24_packaging.tmp.zip'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
saved=json.loads((ROOT/'archive/round23_test/manifest.json').read_text(encoding='utf-8'));assert sha(OLD)==saved[DEST.name]
assert json.loads((ROOT/'results/optimization_v24/verification.json').read_text(encoding='utf-8'))['passed']
names=['ssim_v24.py','qa/preflight_ssim24.py','scripts/check_round24.py','scripts/run_round24.py','scripts/build_round24_supplement.py',
       'scripts/make_round24_plots.py','qa/archive_before_round24.py','qa/check_round24_notebook.py','qa/render_round24_pdf.py','qa/build_round24_package.py','qa/check_round24_artifacts.py']
names += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'results/optimization_v24').rglob('*.json')) if not p.name.startswith('progress_')]
names += [f'results/optimization_v24/ssim_seed{seed}/last.pt' for seed in [42,123]]
names += ['results/figures/round24_normal_mse.png','results/figures/round24_validation.png']
files={}
for name in names:
    target=SUB/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target);files[name]=target.read_bytes()
for name in ['AD_HW2_SSIM_AE_唐懷毅_P77151087.docx','AD_HW2_SSIM_AE.ipynb','README_SSIM_AE.txt']:files[name]=(SUB/name).read_bytes()
prefix=('最新第24輪補充　2026 年 10 月 13 日\n已完成兩個 SSIM AE 的正常資料訓練，四組損失／分數方法的兩初始化、兩組五折內部驗證。'
        '詳見 README_SSIM_AE.txt、AD_HW2_SSIM_AE.ipynb 與 SSIM AE 補充報告。此次未新增官方 Test，累計維持五次。'
        '以下 Test 與第1至23輪敘述為歷史紀錄。\n\n').encode('utf-8')
for p in [OLD,DEST,TEMP]:assert ROOT.resolve() in p.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist());files['README.txt']=prefix+old.read('README.txt');(SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for name,value in sorted(files.items()):
            if name!='README.txt':out.writestr(name,value)
with zipfile.ZipFile(TEMP) as a:assert a.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/round24_package_manifest.json').write_text(json.dumps(dict(prior_zip_sha256=sha(OLD),zip_sha256=sha(DEST),added_or_updated={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged verified Round24 supplement.')
