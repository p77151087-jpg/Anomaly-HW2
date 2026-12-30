"""Extend the verified Round27 ZIP with the audited inpainting supplement."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v28'
OLD=ROOT/'archive/round27/AD_HW2_唐懷毅_P77151087.zip';DEST=ROOT/OLD.name;TEMP=ROOT/'round28_packaging.tmp.zip'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
saved=json.loads((ROOT/'archive/round27/manifest.json').read_text(encoding='utf-8'));assert sha(OLD)==saved[DEST.name]
v=json.loads((DATA/'verification.json').read_text(encoding='utf-8'));assert v['passed'] and not v['official_test_loaded']
names=['inpaint_v28.py','qa/preflight_inpaint28.py','scripts/check_round28.py','scripts/run_round28.py',
       'scripts/build_round28_supplement.py','scripts/make_round28_plots.py','qa/archive_before_round28.py','qa/check_round28_notebook.py',
       'qa/render_round28_pdf.py','qa/build_round28_package.py','qa/check_round28_artifacts.py','qa/round28_graph_evidence.json']
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.rglob('*.json')) if not p.name.startswith('progress_')]
names += [f'results/optimization_v28/inpaint_seed{seed}/last.pt' for seed in [42,123]]
names += ['results/figures/round28_normal_mse.png','results/figures/round28_validation.png']
names += ['qa/diagnose_round28_components.py']
files={}
for n in names:
    target=SUB/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target);files[n]=target.read_bytes()
for n in ['AD_HW2_Inpaint_AE_唐懷毅_P77151087.docx','AD_HW2_Inpaint_AE.ipynb','README_Inpaint_AE.txt']:files[n]=(SUB/n).read_bytes()
prefix='最新第28輪補充　2026 年 10 月 15 日\n已完成只用正常資料的遮罩補圖AE、兩個訓練種子、同初始化MSE對照、內層選模及兩組五折保留驗證。詳見 README_Inpaint_AE.txt、補充報告與Notebook。沒有新增官方Test，累計維持五次。以下第1至27輪紀錄完整保留。\n\n'.encode('utf-8')
for p in [OLD,DEST,TEMP]:assert ROOT.resolve() in p.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist());files['README.txt']=prefix+old.read('README.txt');(SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for n,value in sorted(files.items()):
            if n!='README.txt':out.writestr(n,value)
with zipfile.ZipFile(TEMP) as a:assert a.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/round28_package_manifest.json').write_text(json.dumps(dict(prior_zip_sha256=sha(OLD),zip_sha256=sha(DEST),added_or_updated={n:hashlib.sha256(x).hexdigest() for n,x in files.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged verified Round28 supplement.')
