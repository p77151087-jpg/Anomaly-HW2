"""Extend the verified Round26 ZIP with the audited normal patch memory supplement."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1];SUB=ROOT/'submission';DATA=ROOT/'results/optimization_v27'
OLD=ROOT/'archive/round26/AD_HW2_唐懷毅_P77151087.zip';DEST=ROOT/OLD.name;TEMP=ROOT/'round27_packaging.tmp.zip'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
saved=json.loads((ROOT/'archive/round26/manifest.json').read_text(encoding='utf-8'));assert sha(OLD)==saved[DEST.name]
v=json.loads((DATA/'verification.json').read_text(encoding='utf-8'));assert v['passed'] and not v['official_test_loaded']
names=['patch_memory_v27.py','qa/preflight_patch27.py','scripts/check_round27.py','scripts/run_round27.py',
       'scripts/build_round27_supplement.py','scripts/make_round27_plots.py','qa/archive_before_round27.py','qa/check_round27_notebook.py',
       'qa/render_round27_pdf.py','qa/build_round27_package.py','qa/check_round27_artifacts.py','qa/round27_graph_evidence.json',
       'qa/diagnose_round27_components.py']
names += [p.relative_to(ROOT).as_posix() for p in sorted(DATA.rglob('*.json')) if not p.name.startswith('progress_')]
names += [f'.cache/patch_memory_v27/bank{seed}.npz' for seed in [42,123]]
names += ['.cache/patch_memory_v27/resnet18-f37072fd.pth']
names += ['results/figures/round27_normal_distance.png','results/figures/round27_validation.png']
names += ['.cache/patch_memory_v27/normalizer.json']
files={}
for n in names:
    target=SUB/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target);files[n]=target.read_bytes()
for n in ['AD_HW2_Patch_Memory_唐懷毅_P77151087.docx','AD_HW2_Patch_Memory.ipynb','README_Patch_Memory.txt']:files[n]=(SUB/n).read_bytes()
prefix='最新第27輪補充　2026 年 10 月 15 日\n已完成固定ImageNet ResNet18正常局部特徵記憶庫、兩個抽樣種子、內層選模與兩組五折保留驗證。詳見 README_Patch_Memory.txt、補充報告與Notebook。沒有新增官方Test，累計維持五次，正式模型仍為原AE。以下第1至26輪紀錄完整保留。\n\n'.encode('utf-8')
for p in [OLD,DEST,TEMP]:assert ROOT.resolve() in p.resolve().parents
with zipfile.ZipFile(OLD) as old:
    assert not set(files).intersection(old.namelist());files['README.txt']=prefix+old.read('README.txt');(SUB/'README.txt').write_bytes(files['README.txt'])
    with zipfile.ZipFile(TEMP,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for info in old.infolist():out.writestr(info,files['README.txt'] if info.filename=='README.txt' else old.read(info.filename))
        for n,value in sorted(files.items()):
            if n!='README.txt':out.writestr(n,value)
with zipfile.ZipFile(TEMP) as a:assert a.testzip() is None
TEMP.replace(DEST)
(ROOT/'qa/round27_package_manifest.json').write_text(json.dumps(dict(prior_zip_sha256=sha(OLD),zip_sha256=sha(DEST),added_or_updated={n:hashlib.sha256(x).hexdigest() for n,x in files.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
print('Packaged verified Round27 supplement.')
