"""Extend the verified Round24 ZIP with the fixed FFL experiment and supplement."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v25'
OLD=ROOT/'archive/round24/AD_HW2_唐懷毅_P77151087.zip';DEST=ROOT/OLD.name;TEMP=ROOT/'round25_packaging.tmp.zip'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
saved=json.loads((ROOT/'archive/round24/manifest.json').read_text(encoding='utf-8'));assert sha(OLD)==saved[DEST.name]
v=json.loads((DATA/'verification.json').read_text(encoding='utf-8'));assert v['passed'] and not v['official_test_loaded']
names=['fourier_v25.py','qa/preflight_fourier25.py','scripts/check_round25.py','scripts/run_round25.py',
       'scripts/build_round25_supplement.py','scripts/make_round25_plots.py','qa/archive_before_round25.py','qa/check_round25_notebook.py',
       'qa/render_round25_pdf.py','qa/build_round25_package.py','qa/check_round25_artifacts.py','qa/round25_graph_evidence.json']
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.rglob('*.json')) if not p.name.startswith('progress_')]
names += [f'results/optimization_v25/ffl_seed{seed}/last.pt' for seed in [42,123]]
names += ['results/figures/round25_normal_mse.png','results/figures/round25_validation.png']
files={}
for n in names:
    target=SUB/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target);files[n]=target.read_bytes()
for n in ['AD_HW2_FFL_AE_唐懷毅_P77151087.docx','AD_HW2_FFL_AE.ipynb','README_FFL_AE.txt']:files[n]=(SUB/n).read_bytes()
prefix=('最新第25輪補充　2026 年 10 月 13 日\n已完成兩個 FFL AE 的正常資料訓練，MSE 與 MSE＋FFL 的匹配對照、內層選模及兩組五折保留驗證。'
        '詳見 README_FFL_AE.txt、AD_HW2_FFL_AE.ipynb 與 FFL AE 補充報告。此次未新增官方 Test，累計維持五次，正式模型仍為原第四輪 AE。'
        '以下第1至24輪與 Test 敘述為完整保留的歷史紀錄。\n\n').encode('utf-8')
for p in [OLD,DEST,TEMP]:assert ROOT.resolve() in p.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist());files['README.txt']=prefix+old.read('README.txt');(SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for n,value in sorted(files.items()):
            if n!='README.txt':out.writestr(n,value)
with zipfile.ZipFile(TEMP) as a:assert a.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/round25_package_manifest.json').write_text(json.dumps(dict(prior_zip_sha256=sha(OLD),zip_sha256=sha(DEST),added_or_updated={n:hashlib.sha256(x).hexdigest() for n,x in files.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged verified Round25 supplement.')
