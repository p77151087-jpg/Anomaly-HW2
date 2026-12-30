"""Extend the verified Round29 ZIP with six audited new AE models and results."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v30'
OLD=ROOT/'archive/round29/AD_HW2_唐懷毅_P77151087.zip';DEST=ROOT/OLD.name;TEMP=ROOT/'round30_packaging.tmp.zip'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
saved=json.loads((ROOT/'archive/round29/manifest.json').read_text(encoding='utf-8'));assert sha(OLD)==saved[DEST.name]
v=json.loads((DATA/'verification.json').read_text(encoding='utf-8'));assert v['passed'] and not v['official_test_loaded'] and v['neural_training']
names=['contractive_v30.py','qa/preflight_contractive30.py','scripts/check_round30.py','scripts/run_round30.py',
       'scripts/build_round30_supplement.py','scripts/make_round30_plots.py','qa/archive_before_round30.py','qa/check_round30_notebook.py',
       'qa/render_round30_pdf.py','qa/build_round30_package.py','qa/check_round30_artifacts.py','qa/round30_graph_evidence.json']
names += ['scripts/check_round30_numerics.py','scripts/run_round30_verified.py','qa/round30_numeric_audit_diagnosis.json','qa/round30_numeric_audit_amendment.json','qa/round30_verification.log']
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.rglob('*.json')) if not p.name.startswith('progress_')]
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.glob('*/last.pt'))]
assert sum(n.endswith('.pt') for n in names)==6
names += ['results/figures/round30_normal_mse.png','results/figures/round30_validation.png']
files={}
for n in names:
    target=SUB/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target);files[n]=target.read_bytes()
for n in ['AD_HW2_Contractive_AE_唐懷毅_P77151087.docx','AD_HW2_Contractive_AE.ipynb','README_Contractive_AE.txt']:files[n]=(SUB/n).read_bytes()
decision='通過內部採用條件，仍需新資料確認。' if v['adopt_candidate'] else '未通過採用條件，正式模型維持原AE。'
prefix=('最新第30輪補充　2026 年 10 月 16 日\n已完成同精度MSE、較弱及較強Contractive AE共六個新模型，固定20epochs、兩個種子、內層選模及兩組五折保留驗證。'+decision+'本輪未讀Test，累計維持五次。詳見 README_Contractive_AE.txt。以下第1至29輪紀錄完整保留。\n\n').encode('utf-8')
for p in [OLD,DEST,TEMP]:assert ROOT.resolve() in p.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist());files['README.txt']=prefix+old.read('README.txt');(SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for n,value in sorted(files.items()):
            if n!='README.txt':out.writestr(n,value)
with zipfile.ZipFile(TEMP) as a:assert a.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/round30_package_manifest.json').write_text(json.dumps(dict(prior_zip_sha256=sha(OLD),zip_sha256=sha(DEST),added_or_updated={n:hashlib.sha256(x).hexdigest() for n,x in files.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged independently verified Round30 supplement.')
