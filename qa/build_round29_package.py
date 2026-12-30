"""Extend the verified Round28 ZIP with the independently audited axis weighting."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v29'
OLD=ROOT/'archive/round28/AD_HW2_唐懷毅_P77151087.zip';DEST=ROOT/OLD.name;TEMP=ROOT/'round29_packaging.tmp.zip'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
saved=json.loads((ROOT/'archive/round28/manifest.json').read_text(encoding='utf-8'));assert sha(OLD)==saved[DEST.name]
v=json.loads((DATA/'verification.json').read_text(encoding='utf-8'));assert v['passed'] and not v['official_test_loaded'] and not v['neural_training']
names=['robust_geometry_v29.py','qa/preflight_robust29.py','scripts/check_round29.py','scripts/run_round29.py',
       'scripts/build_round29_supplement.py','scripts/make_round29_plots.py','qa/archive_before_round29.py','qa/check_round29_notebook.py',
       'qa/render_round29_pdf.py','qa/build_round29_package.py','qa/check_round29_artifacts.py','qa/round29_graph_evidence.json']
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.rglob('*.json')) if not p.name.startswith('progress_')]
names += ['results/figures/round29_validation.png','results/figures/round29_weight_ess.png']
files={}
for n in names:
    target=SUB/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target);files[n]=target.read_bytes()
for n in ['AD_HW2_Robust_Geometry_唐懷毅_P77151087.docx','AD_HW2_Robust_Geometry.ipynb','README_Robust_Geometry.txt']:files[n]=(SUB/n).read_bytes()
prefix='最新第29輪補充　2026 年 10 月 15 日\n已完成固定AE之橢圓軸長交叉預測重加權、兩個校正分組種子、內層選模與兩組五折保留驗證。四組均小幅提升，但兩組95%差值區間跨零，未通過採用條件。正式模型維持原AE；本輪未讀Test，累計維持五次。詳見 README_Robust_Geometry.txt。以下第1至28輪紀錄完整保留。\n\n'.encode('utf-8')
for p in [OLD,DEST,TEMP]:assert ROOT.resolve() in p.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist());files['README.txt']=prefix+old.read('README.txt');(SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for n,value in sorted(files.items()):
            if n!='README.txt':out.writestr(n,value)
with zipfile.ZipFile(TEMP) as a:assert a.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/round29_package_manifest.json').write_text(json.dumps(dict(prior_zip_sha256=sha(OLD),zip_sha256=sha(DEST),added_or_updated={n:hashlib.sha256(x).hexdigest() for n,x in files.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged independently verified Round29 supplement.')
